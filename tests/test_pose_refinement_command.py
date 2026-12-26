"""
`specter refine poses`: the Gauss-Newton refiner, the pose write-back, and the command.

Particles are simulated at known poses, with noise, and refined from poses
perturbed by a known amount, so the fit has a truth to be compared with.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import roma
import torch

from specter.config import PoseRefinementConfig
from specter.ghostbuster import Reconstructor
from specter.ghostbuster._pose_refinement import PoseRefiner
from specter.imaging import CTF, Poses, Specimen
from specter.settings import Optics, Propagation

BOX, VOXEL, DOSE, N = 32, 1.5, 1600.0, 16


def _volume() -> torch.Tensor:
    """Twelve narrow blobs: enough small features that every rotation shows."""
    g = torch.Generator().manual_seed(3)
    axis = torch.arange(BOX, dtype=torch.float32) - BOX / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    volume = torch.zeros(BOX, BOX, BOX)
    for _ in range(12):
        c = (torch.rand(3, generator=g) - 0.5) * 14
        volume += 10.0 * torch.exp(
            -((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / 1.5
        )
    return volume


def _truth() -> tuple[Poses, CTF]:
    ctf = CTF.from_values(
        torch.linspace(4000.0, 6000.0, N),
        astigmatism=torch.full((N,), 300.0),
        astigmatism_angle=torch.linspace(0.0, 90.0, N),
        cs=2.7,
    )
    return Poses.random(N, shift=1.0, seed=0), ctf


def _model(
    quaternions: torch.Tensor, shifts: torch.Tensor, scattering_model: str = "rytov"
) -> Reconstructor:
    return Reconstructor(
        _volume(),
        VOXEL,
        quaternions.clone(),
        shifts.clone(),
        dict(_truth()[1].params),
        300.0,
        DOSE,
        propagation=Propagation(scattering_model=scattering_model),
        micro_batchsize=None,
    )


def _images(scattering_model: str = "rytov") -> torch.Tensor:
    """Noisy images at the true poses, a thirtieth of the counts' shot noise."""
    poses, _ = _truth()
    with torch.no_grad():
        images = _model(poses.quaternions, poses.shifts, scattering_model)(
            torch.arange(N)
        )
    g = torch.Generator().manual_seed(1)
    return images + 0.03 * images.mean().sqrt() * torch.randn(images.shape, generator=g)


def _perturbed(degrees: float, shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The true poses turned by `degrees` and moved by `shift` Angstrom, RMS."""
    poses, _ = _truth()
    g = torch.Generator().manual_seed(2)
    turn = torch.randn(N, 3, generator=g) * math.radians(degrees) / math.sqrt(3)
    quaternions = roma.quat_product(roma.rotvec_to_unitquat(turn), poses.quaternions)
    return quaternions, poses.shifts + shift / math.sqrt(2) * torch.randn(
        N, 2, generator=g
    )


def _errors(model: Reconstructor) -> tuple[float, float]:
    """RMS rotation (degrees) and shift (Angstrom) error against the truth."""
    poses, _ = _truth()
    angle = roma.rotmat_geodesic_distance(
        roma.unitquat_to_rotmat(model.rotations),
        roma.unitquat_to_rotmat(poses.quaternions),
    )
    moved = (model.translations - poses.shifts).norm(dim=-1)
    return (
        float(torch.rad2deg(angle).square().mean().sqrt()),
        float(moved.square().mean().sqrt()),
    )


MODELS = ["rytov", "projection", "firstborn", "ctf", "multislice"]


@pytest.mark.parametrize("scattering_model", MODELS)
@pytest.mark.parametrize("magnified", [False, True])
def test_jacobians_match_backpropagation(scattering_model: str, magnified: bool):
    """
    Every column of both Jacobians against the gradient of the whole model.

    A forward-mode tangent dropped on the way gives a column of zeros and no
    error, so each unknown is compared on its own.
    """
    poses, _ = _truth()
    model = _model(poses.quaternions, poses.shifts, scattering_model)
    if magnified:
        matrix = torch.tensor([[1.006, 0.001], [0.001, 0.995]])
        model.anisomag = matrix.expand(N, 2, 2).clone()
    refiner = PoseRefiner(model, torch.zeros(N, BOX, BOX), 2.2 * VOXEL)
    idx = torch.arange(4)
    q, t = model.rotations[idx], model.translations[idx]
    transfer = refiner._transfer(idx)
    # Smooth, so that the finite step is judged inside the band it is set for.
    g = torch.Generator().manual_seed(4)
    noise = torch.fft.fft2(torch.randn(4, BOX, BOX, generator=g))
    window = torch.exp(-((refiner._k * 3 * VOXEL) ** 2))
    cotangent = torch.fft.ifft2(noise * window).real

    turn = torch.zeros(4, 3, requires_grad=True)
    shift = t.clone().requires_grad_()
    waves = Specimen(refiner._volume, VOXEL).scatter(
        Poses(roma.quat_product(roma.rotvec_to_unitquat(turn), q), shift, idx),
        voltage=300.0,
        **refiner._scatter,
    )
    (model.images_from_waves(waves, idx) * cotangent).sum().backward()
    expected = torch.cat([turn.grad, shift.grad], dim=1)
    size = expected.norm(dim=0)
    assert (size > 0).all()
    bases = []
    for responses, tolerance in (
        (refiner._forward_mode, 1e-3),
        (refiner._finite_difference, 0.05),
    ):
        base, jacobian = responses(idx, transfer, q, t)
        columns = torch.fft.ifft2(jacobian).real
        found = torch.einsum("ubhw,bhw->bu", columns, cotangent)
        assert ((found - expected).norm(dim=0) < tolerance * size).all()
        bases.append(base)
    assert torch.allclose(*bases, atol=1e-3 * float(bases[0].abs().max()))


def test_a_lost_derivative_is_an_error(monkeypatch):
    """A stage that ignores the pose's tangent must not pass for a zero slope."""
    poses, _ = _truth()
    model = _model(poses.quaternions, poses.shifts)
    refiner = PoseRefiner(model, _images(), 2.2 * VOXEL, jacobian="forward_mode")
    waves = refiner._waves(model.rotations[:4], model.translations[:4])
    monkeypatch.setattr(refiner, "_waves", lambda quaternions, shifts: waves)
    with pytest.raises(RuntimeError, match="lost the derivative"):
        idx = torch.arange(4)
        refiner._forward_mode(
            idx, refiner._transfer(idx), model.rotations[:4], model.translations[:4]
        )


@pytest.mark.parametrize("scattering_model", ["rytov", "multislice"])
def test_both_jacobians_refine_to_the_same_poses(scattering_model: str):
    images = _images(scattering_model)
    refined = []
    for jacobian in ("finite_difference", "forward_mode"):
        model = _model(*_perturbed(0.6, 0.3), scattering_model)
        result = PoseRefiner(model, images, 2.2 * VOXEL, jacobian=jacobian).refine()
        refined.append(model)
    angle = roma.rotmat_geodesic_distance(
        *(roma.unitquat_to_rotmat(m.rotations) for m in refined)
    )
    noise = result.covariance.diagonal(dim1=1, dim2=2)
    assert angle.square().mean() < 0.1**2 * noise[:, :3].sum(-1).mean()
    moved = (refined[0].translations - refined[1].translations).square().sum(-1)
    assert moved.mean() < 0.1**2 * noise[:, 3:].sum(-1).mean()


@pytest.mark.parametrize("scattering_model", ["rytov", "multislice"])
def test_refinement_reaches_the_noise_limit(scattering_model: str):
    """
    Perturbed poses come back to where a start from the truth settles, which
    is the spread the Gauss-Newton covariance predicts.
    """
    images = _images(scattering_model)
    poses, _ = _truth()
    settled = _model(poses.quaternions, poses.shifts, scattering_model)
    result = PoseRefiner(settled, images, 2.2 * VOXEL).refine()
    limit = _errors(settled)
    sigma = result.covariance.diagonal(dim1=1, dim2=2)
    predicted = (
        float(torch.rad2deg(sigma[:, :3].sum(-1).mean().sqrt())),
        float(sigma[:, 3:].sum(-1).mean().sqrt()),
    )
    for measured, expected in zip(limit, predicted, strict=True):
        assert 0.5 * expected < measured < 2.0 * expected

    model = _model(*_perturbed(0.6, 0.3), scattering_model)
    before = _errors(model)
    result = PoseRefiner(model, images, 2.2 * VOXEL).refine()
    after = _errors(model)
    for was, now, floor in zip(before, after, limit, strict=True):
        assert was > 4 * floor
        assert now < 2 * floor
    # What is reported is what was applied.
    q, _ = _perturbed(0.6, 0.3)
    applied = roma.quat_product(roma.rotvec_to_unitquat(result.rotation.float()), q)
    assert torch.allclose(
        roma.unitquat_to_rotmat(applied),
        roma.unitquat_to_rotmat(model.rotations),
        atol=1e-5,
    )


def test_a_coarse_start_recovers_poses_a_fine_one_cannot():
    """Three degrees off is outside the basin at the band limit, inside it at 12 A."""
    images = _images()
    fine = _model(*_perturbed(3.0, 2.5))
    PoseRefiner(fine, images, 2.2 * VOXEL).refine()
    coarse = _model(*_perturbed(3.0, 2.5))
    PoseRefiner(coarse, images, 2.2 * VOXEL).refine(start_resolution=12.0)
    assert _errors(coarse)[0] < 0.25 * _errors(fine)[0]
    assert _errors(coarse)[0] < 0.3


def test_batching_does_not_change_the_refinement():
    images = _images()
    one = _model(*_perturbed(0.6, 0.3))
    PoseRefiner(one, images, 2.2 * VOXEL, batchsize=N).refine()
    many = _model(*_perturbed(0.6, 0.3))
    PoseRefiner(many, images, 2.2 * VOXEL, batchsize=5).refine()
    assert torch.allclose(one.rotations, many.rotations, atol=1e-4)
    assert torch.allclose(one.translations, many.translations, atol=1e-3)


def test_the_default_batch_follows_the_volume_when_every_pose_is_one():
    """
    Under multislice a stencil pose is a whole posed volume: a batch scaled
    by the image area alone ran a 44 GiB GPU out of memory at a box of 560.
    """
    from specter.ghostbuster._pose_refinement import _default_batchsize

    assert _default_batchsize(432, "surface") == 32
    assert _default_batchsize(560, "surface") == 19
    assert _default_batchsize(560, "exact") == 1
    assert _default_batchsize(128, "exact") < _default_batchsize(128, "surface")


@pytest.mark.parametrize(
    "scattering_model, optics",
    [
        ("rytov", Optics()),
        ("rytov", Optics(aberration_backend="legacy")),
        ("rytov", Optics(phase_plate="volta", phase_plate_cuton=0.02)),
        ("firstborn", Optics()),
        ("projection", Optics()),
        ("multislice", Optics()),
        ("ctf", Optics()),
    ],
)
def test_a_reused_transfer_function_gives_the_forward_models_images(
    scattering_model: str, optics: Optics
):
    """
    The transfer function read off a point's response, against the forward
    model evaluating its own, whatever the scattering model and the optics.
    """
    poses, ctf = _truth()
    params = dict(ctf.params) | {
        "phaseshift": torch.linspace(0.2, 1.2, N),
        "tiltx": torch.full((N,), 2e-4),
    }
    model = Reconstructor(
        _volume(),
        VOXEL,
        poses.quaternions,
        poses.shifts,
        params,
        300.0,
        DOSE,
        bfactor=20.0,
        propagation=Propagation(scattering_model=scattering_model),
        optics=optics,
        micro_batchsize=None,
    )
    refiner = PoseRefiner(model, torch.zeros(N, BOX, BOX), 2.2 * VOXEL)
    idx = torch.arange(3, 9)
    twice = idx.repeat(2)
    waves = refiner._waves(model.rotations[twice], model.translations[twice])
    images = refiner._images(waves, idx, refiner._transfer(idx))
    expected = model(idx).detach()
    contrast = (expected - expected.mean()).std()
    for part in images.unflatten(0, (2, len(idx))):
        assert (part - expected).abs().max() < 1e-3 * contrast


def _columns(
    quaternions: torch.Tensor, shifts: torch.Tensor, anisomag: np.ndarray
) -> dict[str, np.ndarray]:
    params, n = _truth()[1].params, N
    zeros = np.zeros((n, 2), np.float32)
    return {
        "uid": np.arange(n, dtype=np.uint64) + 7,
        "blob/path": np.array(["in.mrcs"] * n),
        "blob/idx": np.arange(n, dtype=np.uint32),
        "blob/psize_A": np.full(n, VOXEL, np.float32),
        "blob/sign": np.ones(n, np.float32),
        "alignments3D/split": (np.arange(n) % 2).astype(np.uint32),
        "alignments3D/shift": (shifts / VOXEL).numpy().astype(np.float32),
        "alignments3D/psize_A": np.full(n, VOXEL, np.float32),
        "alignments3D/pose": roma.unitquat_to_rotvec(quaternions).numpy(),
        "alignments3D/alpha": np.ones(n, np.float32),
        "ctf/cs_mm": np.full(n, 2.7, np.float32),
        "ctf/df1_A": params["dfu"].numpy(),
        "ctf/df2_A": params["dfv"].numpy(),
        "ctf/df_angle_rad": np.deg2rad(params["dfang"].numpy()),
        "ctf/amp_contrast": np.zeros(n, np.float32),
        "ctf/accel_kv": np.full(n, 300.0, np.float32),
        "ctf/tilt_A": zeros,
        "ctf/shift_A": zeros,
        "ctf/trefoil_A": zeros,
        "ctf/phase_shift_rad": np.zeros(n, np.float32),
        "ctf/tetra_A": np.zeros((n, 4), np.float32),
        "ctf/anisomag": np.tile(anisomag.astype(np.float32), (n, 1)),
    }


def test_written_poses_read_back_unchanged(tmp_path: Path):
    """
    Through anisotropic magnification and a beam shift, which the reader
    folds into the shifts: writing without undoing them put shifts 0.25 A
    off on EMPIAR-10551.
    """
    from cryosparc.dataset import Dataset

    from specter.io import extract_parameters_from_csfile, write_poses_to_dataset

    poses, _ = _truth()
    source = _columns(
        poses.quaternions, poses.shifts, np.array([0.009, 0.003, -0.002, -0.006])
    )
    source["ctf/shift_A"] = np.tile(np.array([0.4, -0.7], np.float32), (N, 1))
    path = tmp_path / "in.cs"
    Dataset(allocate=source).save(str(path))
    quaternions, shifts = _perturbed(1.0, 2.0)
    rows = np.arange(1, N, 2)
    dataset = Dataset.load(str(path))
    write_poses_to_dataset(dataset, rows, quaternions[rows], shifts[rows])
    dataset.save(str(path))
    read = extract_parameters_from_csfile(str(path))
    assert torch.allclose(
        roma.unitquat_to_rotmat(read[3][rows]),
        roma.unitquat_to_rotmat(quaternions[rows]),
        atol=1e-5,
    )
    assert torch.allclose(read[4][rows].float(), shifts[rows], atol=1e-4)
    assert not torch.allclose(read[4][rows].float(), poses.shifts[rows], atol=0.1)


def _write_dataset(tmp_path: Path) -> PoseRefinementConfig:
    from cryosparc.dataset import Dataset

    from specter.io import write_mrc

    images = _images()
    level = DOSE * VOXEL**2
    cs, stack = tmp_path / "in.cs", tmp_path / "in.mrcs"
    Dataset(allocate=_columns(*_perturbed(0.6, 0.3), np.zeros(4))).save(str(cs))
    write_mrc(str(stack), (images - level) / level**0.5, VOXEL)
    for half in "AB":
        write_mrc(str(tmp_path / f"{half}.mrc"), _volume(), VOXEL)
    return PoseRefinementConfig(
        cs_path=str(cs),
        images_path=str(stack),
        map_A=str(tmp_path / "A.mrc"),
        map_B=str(tmp_path / "B.mrc"),
        dose=DOSE,
        max_resolution=2.2 * VOXEL,
        device="cpu",
        output_dir=str(tmp_path / "out"),
        project="p",
    )


def test_the_command_writes_a_refined_csfile(tmp_path: Path):
    """End to end: only the pose and the shift change, towards the truth."""
    from cryosparc.dataset import Dataset

    from specter.io import extract_parameters_from_csfile
    from specter.pipelines import run_pose_refinement

    config = _write_dataset(tmp_path)
    out = run_pose_refinement(config)
    before, after = Dataset.load(config.cs_path), Dataset.load(str(out))
    changed = {f for f in before.fields() if not np.array_equal(before[f], after[f])}
    assert changed == {"alignments3D/pose", "alignments3D/shift"}

    poses, _ = _truth()

    def error(path: str) -> tuple[float, float]:
        read = extract_parameters_from_csfile(path)
        angle = roma.rotmat_geodesic_distance(
            roma.unitquat_to_rotmat(read[3]), roma.unitquat_to_rotmat(poses.quaternions)
        )
        return float(torch.rad2deg(angle).mean()), float(
            (read[4] - poses.shifts).norm(dim=-1).mean()
        )

    was, now = error(config.cs_path), error(str(out))
    assert now[0] < 0.35 * was[0] and now[1] < 0.35 * was[1]
    assert (out.parent / "corrections.png").is_file()


def test_a_failing_half_is_reported(tmp_path: Path):
    from specter.pipelines import run_pose_refinement

    config = _write_dataset(tmp_path)
    config.max_resolution = 25.0  # coarser than the 20 A the band starts at
    with pytest.raises(RuntimeError, match="max_resolution"):
        run_pose_refinement(config)


def test_a_starfile_refines_to_the_same_poses(tmp_path: Path):
    from dataclasses import replace

    import mrcfile

    from specter.io import (
        convert_csfile_to_starfile,
        extract_particle_parameters,
        write_mrc,
    )
    from specter.pipelines import run_pose_refinement

    config = _write_dataset(tmp_path)
    path = str(tmp_path / "in.star")
    convert_csfile_to_starfile(str(config.cs_path), path, symmetry="C1")
    # A .star file records no data sign: RELION's stacks are inverted.
    stack = str(tmp_path / "inverted.mrcs")
    with mrcfile.open(config.images_path) as mrc:
        write_mrc(stack, torch.from_numpy(-mrc.data), VOXEL)
    star = replace(config, cs_path=None, star_path=path, images_path=stack)
    a, b = (extract_particle_parameters(run_pose_refinement(c)) for c in (config, star))
    same = (a.rotations * b.rotations).sum(1).abs()
    torch.testing.assert_close(same, torch.ones_like(same), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        a.translations_angstrom, b.translations_angstrom, atol=1e-2, rtol=0
    )
