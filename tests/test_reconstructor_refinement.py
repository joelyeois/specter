"""
Gradients of `Reconstructor`'s forward model in the poses, shifts and defocus,
against ground truth: descending them finds the true values.

Images are simulated noiselessly at known poses, shifts and defoci from a
small synthetic volume; an optimiser here starts from the true volume,
frozen, with one parameter group perturbed, and must bring it back. Each
group recovers its truth to well under a tenth of its perturbation; with
Poisson noise they settle where a start from the truth also settles, the
noise-limited optimum (measured on 6BDF at 4 A, 16 particles at 50 e/A^2:
0.14 degrees, 0.07 A and 3 A).
"""

from __future__ import annotations

import math

import pytest
import roma
import torch
import torch.nn.functional as F

from specter.ghostbuster import Reconstructor
from specter.ghostbuster._losses import mse_loss
from specter.imaging import CTF, Exposure, Poses, Specimen, simulate_particles
from specter.settings import Propagation

N, BOX, VOXEL, DOSE, VOLTAGE = 8, 32, 4.0, 50.0, 300.0


def _volume() -> torch.Tensor:
    """
    Twelve small Gaussian blobs, seeded and centred on the box.

    Enough small features that every rotation is visible. A few broad blobs
    are not: a small rotation then moves little but their centroid, which a
    shift can stand in for, and joint rotation and shift refinement wanders.
    """
    g = torch.Generator().manual_seed(7)
    axis = torch.arange(BOX, dtype=torch.float32) - BOX / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    centres = (torch.rand(12, 3, generator=g) - 0.5) * 16
    centres -= centres.mean(dim=0)
    sigmas = 1.0 + torch.rand(12, generator=g)
    volts = 5.0 + 5.0 * torch.rand(12, generator=g)
    V = torch.zeros(BOX, BOX, BOX)
    for (cz, cy, cx), sigma, height in zip(centres, sigmas, volts):
        r2 = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2
        V += height * torch.exp(-r2 / (2 * sigma**2))
    return V


@pytest.fixture(scope="module")
def truth() -> tuple[torch.Tensor, Poses, CTF, dict[str, torch.Tensor]]:
    """
    The images under each (scattering model, pose mode) a `Reconstructor`
    resolves to here: the tests refine under a matched forward model. A
    mismatched one biases the fit; trilinear data fitted with exact rotation
    put the defocus 110 A off.
    """
    V = _volume()
    poses = Poses.random(N, shift=4.0, seed=0)
    ctf = CTF.sample(N, defocus=[10000.0, 20000.0], seed=0)
    images = {}
    with torch.no_grad():
        for model, mode in (
            ("multislice", "real"),
            ("multislice", "exact"),
            ("rytov", "surface"),
        ):
            images[model, mode] = simulate_particles(
                Specimen(V, VOXEL),
                poses,
                ctf,
                Exposure(DOSE),
                voltage=VOLTAGE,
                batch_size=N,
                scatter=dict(scattering_model=model, rotate_mode=mode),
                coherence=dict(cc=None),
                camera=dict(noise=None),
            ).array
    return V, poses, ctf, images


def _target(images: dict, model: Reconstructor) -> torch.Tensor:
    """The images simulated under `model`'s own scattering model and pose mode."""
    p = model.propagation
    return images[p.scattering_model, p.rotate_mode]


def _perturbed(
    poses: Poses, ctf: CTF, rotation_deg: float, shift: float, defocus: float
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    axis = F.normalize(torch.randn(N, 3, generator=g), dim=-1)
    turn = roma.rotvec_to_unitquat(axis * math.radians(rotation_deg))
    quaternions = roma.quat_product(turn, poses.quaternions)
    shifts = poses.shifts + shift * torch.randn(N, 2, generator=g)
    params = {k: v.clone() for k, v in ctf.params.items()}
    params["dfu"] = params["dfu"] + defocus
    params["dfv"] = params["dfv"] + defocus
    return quaternions, shifts, params


def _errors(
    model: Reconstructor, poses: Poses, true_dfu: torch.Tensor
) -> dict[str, float]:
    """Mean rotation (degrees), shift (A) and defocus (A) error."""
    q = F.normalize(model.rotations.detach(), dim=-1)
    angle = roma.rotmat_geodesic_distance(
        roma.unitquat_to_rotmat(q), roma.unitquat_to_rotmat(poses.quaternions)
    )
    return {
        "R": float(torch.rad2deg(angle).mean()),
        "T": float((model.translations.detach() - poses.shifts).norm(dim=-1).mean()),
        "D": float((model.dfu.detach() - true_dfu).abs().mean()),
    }


@pytest.mark.parametrize(
    "scattering_model",
    # Multislice refines poses through the exact rotation, Rytov through the
    # surface sampling; both carry the gradient to the pose.
    ["multislice", "rytov"],
)
@pytest.mark.parametrize(
    "groups, steps",
    [("R", 150), ("T", 150), ("D", 150), ("RTD", 200)],
    ids=["rotations", "shifts", "defocus", "joint"],
)
def test_refinement_recovers_the_true_parameters(
    truth, groups: str, steps: int, scattering_model: str
):
    V, poses, ctf, images = truth
    rotation, shift, defocus = 3.0, 2.0, 300.0
    quaternions, shifts, params = _perturbed(
        poses,
        ctf,
        rotation if "R" in groups else 0.0,
        shift if "T" in groups else 0.0,
        defocus if "D" in groups else 0.0,
    )
    model = Reconstructor(
        V.clone(),
        voxel_size=VOXEL,
        quaternions=quaternions,
        translations=shifts,
        ctf_params=params,
        voltage=VOLTAGE,
        dose=DOSE,
        lr=None,
        propagation=Propagation(scattering_model=scattering_model),
    )
    if scattering_model == "rytov":
        assert model.propagation.rotate_mode == "surface"
    before = _errors(model, poses, ctf.params["dfu"])
    leaves = {
        "R": ([model.rotations], 1e-2),
        "T": ([model.translations], 0.1),
        "D": ([model.dfu, model.dfv], 20.0),
    }
    optimizer = torch.optim.Adam(
        [
            {"params": [p.requires_grad_() for p in leaves[g][0]], "lr": leaves[g][1]}
            for g in groups
        ]
    )
    index = torch.arange(N)
    target = _target(images, model)
    for _ in range(steps):
        loss = mse_loss(model(index), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after = _errors(model, poses, ctf.params["dfu"])

    tolerance = {"R": 0.05, "T": 0.02, "D": 2.0}  # degrees, A, A
    for group in groups:
        assert before[group] > 20 * tolerance[group]
        assert after[group] < tolerance[group], (group, before[group], after[group])
