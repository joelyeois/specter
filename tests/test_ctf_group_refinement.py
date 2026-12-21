"""
Per-group astigmatism and mean defocus, and the shared Cs offset, in `Reconstructor`.

The corrections must leave the transfer function unchanged at zero, act in
each particle's own astigmatism frame, carry autograd gradients that agree
with finite differences, and refine back to a known perturbation. The prior
must shrink a group's estimate as a Gaussian posterior does.
"""

from __future__ import annotations

import math

import pytest
import torch

from specter.ghostbuster import Reconstructor
from specter.imaging import CTF, Poses
from specter.settings import Propagation

N, BOX, VOXEL, DOSE, VOLTAGE = 6, 32, 4.0, 50.0, 300.0
GROUPS = torch.tensor([0, 0, 0, 1, 1, 1])


def _volume() -> torch.Tensor:
    """A few seeded Gaussian blobs, enough to give the images CTF rings."""
    g = torch.Generator().manual_seed(3)
    axis = torch.arange(BOX, dtype=torch.float32) - BOX / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    V = torch.zeros(BOX, BOX, BOX)
    for _ in range(8):
        c = (torch.rand(3, generator=g) - 0.5) * 12
        r2 = (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2
        V += 8.0 * torch.exp(-r2 / 3.0)
    return V


def _ctf() -> CTF:
    return CTF.from_values(
        torch.tensor([12000.0, 12500.0, 13000.0, 15000.0, 15500.0, 16000.0]),
        astigmatism=torch.tensor([400.0, 300.0, 500.0, 600.0, 350.0, 450.0]),
        astigmatism_angle=torch.tensor([10.0, 30.0, -20.0, 60.0, 80.0, 45.0]),
        cs=2.7,
    )


def _model(params: dict[str, torch.Tensor], **kwargs) -> Reconstructor:
    poses = Poses.random(N, shift=2.0, seed=0)
    return Reconstructor(
        _volume(),
        VOXEL,
        poses.quaternions,
        poses.shifts,
        {k: v.clone() for k, v in params.items()},
        VOLTAGE,
        DOSE,
        propagation=Propagation(scattering_model="rytov"),
        micro_batchsize=None,
        **kwargs,
    )


def _images(model: Reconstructor) -> torch.Tensor:
    with torch.no_grad():
        return model(torch.arange(N))


def test_zero_corrections_leave_the_images_unchanged():
    params = _ctf().params
    plain = _images(_model(params))
    grouped = _images(_model(params, ctf_groups=GROUPS, lr_A=1.0, lr_M=1.0, lr_Cs=1e-3))
    assert torch.equal(plain, grouped)


def test_an_along_axis_correction_lengthens_the_astigmatism():
    """Component 0 changes dfu - dfv by twice itself and leaves the angle."""
    params = _ctf().params
    offset = torch.tensor([[30.0, 0.0], [-20.0, 0.0]])
    model = _model(params, ctf_groups=GROUPS, astigmatism_offset=offset)
    out = model.refined_ctf()
    shift = offset[GROUPS, 0]
    torch.testing.assert_close(out["dfu"], params["dfu"] + shift)
    torch.testing.assert_close(out["dfv"], params["dfv"] - shift)
    torch.testing.assert_close(out["dfang"], params["dfang"])
    expected = _images(
        _model({**params, "dfu": params["dfu"] + shift, "dfv": params["dfv"] - shift})
    )
    torch.testing.assert_close(_images(model), expected)


def test_a_cross_axis_correction_turns_the_axis_by_half_its_angle():
    """Component 1 is astigmatism at 45 degrees: (h, y) has length hypot(h, y)."""
    params = _ctf().params
    y = 40.0
    model = _model(
        params,
        ctf_groups=GROUPS,
        astigmatism_offset=torch.tensor([[0.0, y], [0.0, y]]),
    )
    out = model.refined_ctf()
    half = 0.5 * (params["dfu"] - params["dfv"])
    mean = 0.5 * (params["dfu"] + params["dfv"])
    new_half = torch.hypot(half, torch.tensor(y))
    torch.testing.assert_close(out["dfu"], mean + new_half)
    torch.testing.assert_close(out["dfv"], mean - new_half)
    turn = torch.rad2deg(0.5 * torch.atan2(torch.tensor(y), half))
    torch.testing.assert_close(out["dfang"], params["dfang"] + turn)
    # As a vector (h cos 2t, h sin 2t), the correction is y along e_perp.
    t = torch.deg2rad(params["dfang"])
    t_new = torch.deg2rad(out["dfang"])
    h_new = 0.5 * (out["dfu"] - out["dfv"])
    delta = torch.stack(
        [
            h_new * torch.cos(2 * t_new) - half * torch.cos(2 * t),
            h_new * torch.sin(2 * t_new) - half * torch.sin(2 * t),
        ],
        -1,
    )
    perp = torch.stack([-torch.sin(2 * t), torch.cos(2 * t)], -1)
    torch.testing.assert_close(delta, y * perp, atol=1e-3, rtol=1e-4)


def test_zero_astigmatism_keeps_finite_gradients():
    params = {**_ctf().params}
    params["dfv"] = params["dfu"].clone()
    model = _model(params, ctf_groups=GROUPS, lr_A=1.0)
    model(torch.arange(N)).sum().backward()
    assert model.astigmatism_offset.grad is not None
    assert torch.isfinite(model.astigmatism_offset.grad).all()


def test_gradients_match_finite_differences():
    """
    Autograd against central differences of the loss for every new term.

    The loss is against images simulated at a different CTF, so its gradient
    is far from zero; the step (a few Angstrom, 1e-4 mm) is small against the
    rings' period and large against float32 rounding.
    """
    torch.manual_seed(0)
    params = _ctf().params
    target_params = {k: v.clone() for k, v in params.items()}
    target_params["dfu"] = target_params["dfu"] + 150.0
    target_params["dfv"] = target_params["dfv"] - 80.0
    target_params["cs"] = target_params["cs"] + 0.05e7
    target = _images(_model(target_params))
    model = _model(
        params,
        ctf_groups=GROUPS,
        astigmatism_offset=torch.tensor([[20.0, -10.0], [5.0, 15.0]]),
        group_defocus_offset=torch.tensor([10.0, -5.0]),
        lr_A=1.0,
        lr_M=1.0,
        lr_Cs=1e-3,
    )
    model = model.double()
    target = target.double()
    idx = torch.arange(N)
    waves = model.exit_waves(idx)

    def loss() -> torch.Tensor:
        return ((model.images_from_waves(waves, idx) - target) ** 2).mean()

    loss().backward()
    for name, step in (
        ("astigmatism_offset", 2.0),
        ("group_defocus_offset", 2.0),
        ("cs_offset", 1e-4),
    ):
        param = getattr(model, name)
        analytic = param.grad.clone().flatten()
        numeric = torch.zeros_like(analytic)
        with torch.no_grad():
            flat = param.data.view(-1)
            for i in range(len(flat)):
                flat[i] += step
                up = float(loss())
                flat[i] -= 2 * step
                down = float(loss())
                flat[i] += step
                numeric[i] = (up - down) / (2 * step)
        assert torch.allclose(
            analytic, numeric, rtol=2e-3, atol=1e-3 * float(numeric.abs().max())
        ), (name, analytic, numeric)


def test_prior_weight_is_the_white_noise_posterior():
    """
    With white noise of variance s2 over P pixels and N particles, the loss
    plus the converted prior is the dataset's negative log-likelihood plus
    the prior, divided by ``N P / (2 s2)``.
    """
    params = _ctf().params
    model = _model(
        params,
        ctf_groups=GROUPS,
        astigmatism_offset=torch.tensor([[10.0, 0.0], [0.0, 20.0]]),
        prior_astigmatism=(5.0, 10.0),
    )
    assert math.isclose(
        float(model.ctf_prior()), 10.0**2 / 50 + 20.0**2 / 200, rel_tol=1e-6
    )
    images = _images(_model(params)) + 0.5
    idx = torch.arange(N)
    out = _images(model)
    loss = model._compute_loss(out, images, idx)
    mse = float(((images - out) ** 2).mean())
    expected = mse + 2 * mse / (N * BOX * BOX) * float(model.ctf_prior())
    assert math.isclose(float(loss), expected, rel_tol=1e-5)


def test_refinement_recovers_a_perturbed_astigmatism():
    """
    Held map and poses, noiseless images made with known corrections (60 A
    in each astigmatism component, 40 A in mean defocus), and a start from
    none: Adam brings every component back to within a few Angstrom.

    The truth is simulated through the corrections themselves, not by
    perturbing dfu/dfv/dfang: a correction acts in the frame of the CTF it
    is applied to, so one built in the true frame and undone in the
    perturbed one would not be a constant per group.
    """
    params = _ctf().params
    start = torch.tensor([[60.0, -60.0], [-60.0, 60.0]])
    defocus = torch.tensor([40.0, -40.0])
    images = _images(
        _model(
            params,
            ctf_groups=GROUPS,
            astigmatism_offset=start,
            group_defocus_offset=defocus,
        )
    )
    model = _model(params, ctf_groups=GROUPS, lr_A=4.0, lr_M=4.0)
    opt = torch.optim.Adam(
        [model.astigmatism_offset, model.group_defocus_offset], lr=4.0
    )
    steps = 200
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    idx = torch.arange(N)
    waves = model.exit_waves(idx)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model.images_from_waves(waves, idx) - images) ** 2).mean()
        loss.backward()
        opt.step()
        schedule.step()
    torch.testing.assert_close(
        model.astigmatism_offset.detach(), start, atol=3.0, rtol=0
    )
    torch.testing.assert_close(
        model.group_defocus_offset.detach(), defocus, atol=3.0, rtol=0
    )


@pytest.mark.parametrize("missing", ["groups", "shape"])
def test_bad_arguments_are_refused(missing: str):
    params = _ctf().params
    if missing == "groups":
        with pytest.raises(ValueError, match="ctf_groups"):
            _model(params, lr_A=1.0)
    else:
        with pytest.raises(ValueError, match="shape"):
            _model(params, ctf_groups=GROUPS, astigmatism_offset=torch.zeros(3, 2))


def test_the_hessian_through_an_anisomag_warp_matches_finite_differences():
    """
    Second derivatives reach the corrections through the detector's anisomag
    warp, whose NUFFT backward is differentiable: the Hessian of the loss in
    each group's astigmatism agrees with central differences of its gradient.
    """
    params = _ctf().params
    target = _images(
        _model(
            params,
            ctf_groups=GROUPS,
            astigmatism_offset=torch.tensor([[80.0, -40.0], [-50.0, 60.0]]),
        )
    ).double()
    anisomag = torch.tensor([[1.01, 0.004], [0.003, 0.995]]).expand(N, 2, 2)
    model = _model(
        params, ctf_groups=GROUPS, lr_A=1.0, anisomag=anisomag.clone()
    ).double()
    idx = torch.arange(N)
    waves = model.exit_waves(idx)
    param = model.astigmatism_offset

    def gradient() -> torch.Tensor:
        loss = ((model.images_from_waves(waves, idx) - target) ** 2).sum()
        return torch.autograd.grad(loss, param, create_graph=True)[0]

    g = gradient()
    rows = [
        torch.autograd.grad(g[:, c].sum(), param, retain_graph=True)[0]
        for c in range(2)
    ]
    analytic = torch.stack(rows, 1)  # (G, c, c'): groups do not couple
    step = 1.0
    numeric = torch.zeros_like(analytic)
    for c in range(2):
        param.data[:, c] += step
        up = gradient().detach()
        param.data[:, c] -= 2 * step
        down = gradient().detach()
        param.data[:, c] += step
        numeric[:, :, c] = (up - down) / (2 * step)
    torch.testing.assert_close(
        analytic, numeric, rtol=1e-3, atol=1e-4 * float(numeric.abs().max())
    )


def test_particle_ctf_groups_reads_the_micrograph_or_exposure_group(tmp_path):
    """
    Micrographs come from location/micrograph_uid when present, else from the
    per-micrograph motion file; groups are numbered by first appearance.
    """
    import numpy as np
    from cryosparc.dataset import Dataset

    from specter.io import particle_ctf_groups

    paths = np.array(
        [
            "J1/m/7_motion.npy",
            "J1/m/3_motion.npy",
            "J1/m/7_motion.npy",
            "J1/m/5_motion.npy",
        ]
    )
    motion = tmp_path / "motion.cs"
    Dataset(
        allocate={
            "uid": np.arange(4, dtype=np.uint64),
            "motion/path": paths,
            "ctf/exp_group_id": np.array([2, 2, 2, 9], dtype=np.uint32),
        }
    ).save(str(motion))
    np.testing.assert_array_equal(
        particle_ctf_groups(motion, "micrograph"), [0, 1, 0, 2]
    )
    np.testing.assert_array_equal(
        particle_ctf_groups(motion, "exposure_group"), [0, 0, 0, 1]
    )

    located = tmp_path / "located.cs"
    Dataset(
        allocate={
            "uid": np.arange(4, dtype=np.uint64),
            "location/micrograph_uid": np.array([11, 11, 4, 4], dtype=np.uint64),
            "motion/path": paths,
        }
    ).save(str(located))
    np.testing.assert_array_equal(
        particle_ctf_groups(located, "micrograph"), [0, 0, 1, 1]
    )

    bare = tmp_path / "bare.cs"
    Dataset(allocate={"uid": np.arange(4, dtype=np.uint64)}).save(str(bare))
    with pytest.raises(ValueError, match="cannot be grouped"):
        particle_ctf_groups(bare, "micrograph")
