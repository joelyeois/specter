"""
`specter refine ctf`: the Gauss-Newton refiner, the prior width, and the command.

Particles are simulated through known per-micrograph corrections, with noise,
so the fit has a truth to be compared with.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from specter.config import CTFRefinementConfig
from specter.ghostbuster import Reconstructor
from specter.ghostbuster._ctf_refinement import AstigmatismRefiner, prior_width
from specter.imaging import CTF, Exposure, Poses
from specter.settings import Propagation

BOX, VOXEL, DOSE, GROUPS, PER_GROUP = 32, 1.5, 1600.0, 6, 8
N = GROUPS * PER_GROUP


def _volume() -> torch.Tensor:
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


def _model(
    groups: torch.Tensor,
    truth: torch.Tensor | None = None,
    scattering_model: str = "rytov",
) -> Reconstructor:
    n = len(groups)
    poses = Poses.random(n, shift=1.0, seed=0)
    ctf = CTF.from_values(
        torch.linspace(4000.0, 6000.0, n),
        astigmatism=torch.full((n,), 300.0),
        astigmatism_angle=torch.linspace(0.0, 90.0, n),
        cs=2.7,
    )
    return Reconstructor(
        _volume(),
        VOXEL,
        poses.quaternions,
        poses.shifts,
        dict(ctf.params),
        300.0,
        DOSE,
        propagation=Propagation(scattering_model=scattering_model),
        ctf_groups=groups,
        astigmatism_offset=truth,
        micro_batchsize=None,
    )


def _data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Groups, true corrections and noisy images made with them."""
    groups = torch.arange(GROUPS).repeat_interleave(PER_GROUP)
    g = torch.Generator().manual_seed(1)
    truth = 60.0 * torch.randn(GROUPS, 2, generator=g)
    with torch.no_grad():
        images = _model(groups, truth)(torch.arange(N))
    # A fifth of the counts' shot noise: at full noise these few particles
    # determine a correction only to 41 A, by the fit's own curvature.
    noise = 0.2 * images.mean().sqrt() * torch.randn(images.shape, generator=g)
    return groups, truth, images + noise


def _objective(refiner: AstigmatismRefiner) -> float:
    idx = torch.arange(N)
    with torch.no_grad():
        residual = refiner._residual(refiner.model(idx).float(), idx)
    return float((residual.abs().double() ** 2 * refiner._weight).sum())


def _equations(refiner: AstigmatismRefiner) -> tuple[torch.Tensor, torch.Tensor]:
    """The whole set's gradient and Gauss-Newton matrices, block by block."""
    members = torch.arange(GROUPS)
    gradient = torch.zeros(GROUPS, 2, dtype=torch.float64)
    matrix = torch.zeros(GROUPS, 2, 2, dtype=torch.float64)
    with torch.no_grad():
        for idx in (i for block in refiner._blocks for i in block):
            waves = refiner.model.exit_waves(idx)
            _, g, m = refiner._normal_equations(waves, idx, members)
            gradient += g
            matrix += m
    return gradient, matrix


def test_the_refinement_reaches_the_minimum_a_grid_finds():
    """The converged corrections are where a scan of the objective is lowest."""
    groups, truth, images = _data()
    model = _model(groups)
    refiner = AstigmatismRefiner(model, images, 2 * VOXEL, batchsize=20)
    result = refiner.refine(tolerance=0.02)
    assert result.rms_step < 0.02 and result.iterations < 8
    found = model.astigmatism_offset.detach().clone()
    r = torch.corrcoef(torch.stack([found.ravel(), truth.ravel()]))[0, 1]
    assert float(r) > 0.9
    best = _objective(refiner)
    for c in range(2):
        for delta in (-8.0, 8.0):
            with torch.no_grad():
                model.astigmatism_offset.copy_(found)
                model.astigmatism_offset[:, c] += delta
            assert _objective(refiner) > best


@pytest.mark.parametrize(
    "scattering_model", ["rytov", "projection", "firstborn", "ctf", "multislice"]
)
@pytest.mark.parametrize("warped", [False, True], ids=["plain", "anisomag"])
def test_the_derivatives_follow_the_forward_model(
    scattering_model: str, warped: bool
) -> None:
    """
    The gradient assembled from forward-mode responses is the one
    backpropagation takes through the same model, whichever model it is.
    """
    groups, truth, images = _data()
    model = _model(groups, 0.3 * truth, scattering_model)
    if warped:
        matrix = torch.tensor([[1.01, 0.004], [0.003, 0.995]])
        model.anisomag = matrix.expand(N, 2, 2).clone()
    refiner = AstigmatismRefiner(model, images, 2 * VOXEL)
    gradient, _ = _equations(refiner)

    idx = torch.arange(N)
    offset = model.astigmatism_offset = refiner.offset.clone().requires_grad_(True)
    residual = refiner._residual(model(idx).float(), idx)
    loss = ((residual.real**2 + residual.imag**2) * refiner._weight).sum()
    (expected,) = torch.autograd.grad(loss, offset)
    torch.testing.assert_close(
        gradient.float(), expected, rtol=1e-3, atol=1e-3 * float(expected.abs().max())
    )


def test_the_responses_match_their_closed_form() -> None:
    """
    For a model that images an exit wave, the astigmatism's derivative is
    known: ``i pi lambda k^2 cos 2(phi - t)`` times the wave's transform.
    """
    import math

    from specter.constants import energy_to_wavelength

    groups, _, images = _data()
    model = _model(groups)
    refiner = AstigmatismRefiner(model, images, 2 * VOXEL)
    idx = torch.arange(N)
    with torch.no_grad():
        waves = model.exit_waves(idx)
        _, responses = refiner._responses(waves, idx)
        wave = waves.apply_ctf(model._ctf(idx), backend=model.optics.aberration_backend)
        n = wave.array.shape[-1]
        f = torch.fft.fftfreq(n, waves.pad_nxy * waves.pixel_size / n)
        y, x = torch.meshgrid(f, f, indexing="ij")
        turn = 2 * (torch.atan2(y, x) - torch.deg2rad(model.dfang)[:, None, None])
        chi = math.pi * float(energy_to_wavelength(300.0)) * (x**2 + y**2)
        for c, pattern in enumerate((torch.cos(turn), torch.sin(turn))):
            change = torch.fft.ifft2(1j * chi * pattern * torch.fft.fft2(wave.array))
            wave_change = 2 * (wave.array.conj() * change).real
            density = wave.intensity(cc=None)
            density = replace(density, array=wave_change)
            expected = density.detect(Exposure(DOSE), noise=None).array
            torch.testing.assert_close(
                responses[c], expected, rtol=0, atol=2e-3 * float(expected.abs().max())
            )


@pytest.mark.parametrize("batchsize", [3, 5, 20])
def test_batching_does_not_change_the_result(batchsize: int) -> None:
    """Also when a micrograph fills several batches (8 particles, 3 or 5 a batch)."""
    groups, _, images = _data()
    whole = AstigmatismRefiner(_model(groups), images, 2 * VOXEL, batchsize=N)
    split = AstigmatismRefiner(_model(groups), images, 2 * VOXEL, batchsize=batchsize)
    split._weight = whole._weight
    seen = torch.cat([idx for block in split._blocks for idx in block])
    assert torch.equal(seen.sort().values, torch.arange(N))
    for block in split._blocks:
        inside = torch.unique(groups[torch.cat(block)])
        assert int(torch.isin(groups, inside).sum()) == sum(map(len, block))
    for refiner in (whole, split):
        refiner.refine(tolerance=1e-3, max_iterations=20)
    torch.testing.assert_close(whole.offset, split.offset, atol=0.05, rtol=0)


def test_the_prior_shrinks_the_corrections():
    groups, _, images = _data()
    sizes = []
    for tau in (None, (5.0, 5.0), (0.001, 0.001)):
        model = _model(groups)
        AstigmatismRefiner(model, images, 2 * VOXEL).refine(tau)
        sizes.append(float(model.astigmatism_offset.detach().abs().mean()))
    assert sizes[0] > sizes[1] > sizes[2]
    assert sizes[2] < 0.01


def test_prior_width_recovers_the_real_spread():
    g = torch.Generator().manual_seed(0)
    real = torch.randn(20000, 2, generator=g) * torch.tensor([30.0, 10.0])
    a = real + 20 * torch.randn(20000, 2, generator=g)
    b = real + 20 * torch.randn(20000, 2, generator=g)
    tau, _ = prior_width(a, b)
    assert tau == pytest.approx((30.0, 10.0), rel=0.05)
    noise, r = prior_width(a - real, b - real)
    assert max(noise) < 3.0 and max(abs(v) for v in r) < 0.05


def _write_dataset(tmp_path: Path) -> tuple[CTFRefinementConfig, np.ndarray]:
    from cryosparc.dataset import Dataset

    from specter.io import write_mrc

    groups, _, images = _data()
    model = _model(groups)
    params, n = model.ctf_params, N
    level = DOSE * VOXEL**2
    cs, stack = tmp_path / "in.cs", tmp_path / "in.mrcs"
    import roma

    zeros = np.zeros((n, 2), np.float32)
    source = {
        "uid": np.arange(n, dtype=np.uint64) + 7,
        "blob/path": np.array(["in.mrcs"] * n),
        "blob/idx": np.arange(n, dtype=np.uint32),
        "blob/psize_A": np.full(n, VOXEL, np.float32),
        "blob/sign": np.ones(n, np.float32),
        "motion/path": np.array([f"m{int(g)}.npy" for g in groups]),
        "alignments3D/split": (np.arange(n) % 2).astype(np.uint32),
        "alignments3D/shift": (model.translations / VOXEL).numpy(),
        "alignments3D/psize_A": np.full(n, VOXEL, np.float32),
        "alignments3D/pose": roma.unitquat_to_rotvec(model.rotations).numpy(),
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
        "ctf/anisomag": np.zeros((n, 4), np.float32),
    }
    Dataset(allocate=source).save(str(cs))
    write_mrc(str(stack), (images - level) / level**0.5, VOXEL)
    for half in "AB":
        write_mrc(str(tmp_path / f"{half}.mrc"), _volume(), VOXEL)
    config = CTFRefinementConfig(
        cs_path=str(cs),
        images_path=str(stack),
        map_A=str(tmp_path / "A.mrc"),
        map_B=str(tmp_path / "B.mrc"),
        dose=DOSE,
        max_resolution=2 * VOXEL,
        device="cpu",
        output_dir=str(tmp_path / "out"),
        project="p",
    )
    return config, groups.numpy()


def test_the_command_writes_a_refined_csfile(tmp_path: Path):
    """End to end: only the three defocus fields change, towards the truth."""
    from cryosparc.dataset import Dataset

    from specter.pipelines import run_ctf_refinement

    config, groups = _write_dataset(tmp_path)
    out = run_ctf_refinement(config)
    before, after = Dataset.load(config.cs_path), Dataset.load(str(out))
    changed = {f for f in before.fields() if not np.array_equal(before[f], after[f])}
    assert changed == {"ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad"}

    def vector(d: Dataset) -> np.ndarray:
        half = (d["ctf/df1_A"] - d["ctf/df2_A"]) / 2
        return half * np.exp(2j * d["ctf/df_angle_rad"].astype(np.float64))

    _, truth, _ = _data()
    axis = np.exp(2j * before["ctf/df_angle_rad"].astype(np.float64))
    applied = (vector(after) - vector(before)) / axis
    expected = truth.numpy()[groups] @ np.array([1, 1j])
    error = np.sqrt(np.mean(np.abs(applied - expected) ** 2))
    assert error < 0.5 * np.sqrt(np.mean(np.abs(expected) ** 2))
    mean = (after["ctf/df1_A"] + after["ctf/df2_A"]) / 2
    np.testing.assert_allclose(
        mean, (before["ctf/df1_A"] + before["ctf/df2_A"]) / 2, atol=0.01
    )
    assert (out.parent / "agreement.png").is_file()


def test_a_failing_half_is_reported(tmp_path: Path):
    from specter.pipelines import run_ctf_refinement

    config, _ = _write_dataset(tmp_path)
    config.max_resolution = 25.0  # coarser than the 20 A the band starts at
    with pytest.raises(RuntimeError, match="max_resolution"):
        run_ctf_refinement(config)


def test_each_half_gets_a_device_and_spare_ones_are_named(monkeypatch):
    from specter.pipelines import _ctf_refinement as pipeline

    monkeypatch.setattr(pipeline, "resolve_available_device", lambda device: device)
    assert pipeline.half_devices("cuda:1") == ["cuda:1", "cuda:1"]
    assert pipeline.half_devices("2,3") == ["cuda:2", "cuda:3"]
    with pytest.warns(UserWarning, match="only cuda:0 and cuda:1 of the 4"):
        assert pipeline.half_devices("0,1,2,3") == ["cuda:0", "cuda:1"]
