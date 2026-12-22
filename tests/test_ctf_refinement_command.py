"""
`specter refine ctf`: the Newton refiner, the prior width, and the command.

Particles are simulated through known per-micrograph corrections, with noise,
so the fit has a truth to be compared with.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from specter.config import CTFRefinementConfig
from specter.ghostbuster import Reconstructor
from specter.ghostbuster._ctf_refinement import AstigmatismRefiner, prior_width
from specter.imaging import CTF, Poses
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


def _model(groups: torch.Tensor, truth: torch.Tensor | None = None) -> Reconstructor:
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
        propagation=Propagation(scattering_model="rytov"),
        ctf_groups=groups,
        astigmatism_offset=truth,
        lr_A=1.0,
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


def test_newton_reaches_the_minimum_a_grid_finds():
    """The converged corrections are where a scan of the objective is lowest."""
    groups, truth, images = _data()
    model = _model(groups)
    refiner = AstigmatismRefiner(model, images, 2 * VOXEL, batchsize=20)
    for _ in range(8):
        last = refiner.step()
    assert last.rms_step < 0.05
    found = model.astigmatism_offset.detach().clone()
    assert (
        float(torch.corrcoef(torch.stack([found.ravel(), truth.ravel()]))[0, 1]) > 0.9
    )
    best = refiner._derivatives()[0]
    for c in range(2):
        for delta in (-8.0, 8.0):
            with torch.no_grad():
                model.astigmatism_offset.copy_(found)
                model.astigmatism_offset[:, c] += delta
            assert refiner._derivatives()[0] > best


def test_batching_does_not_change_the_derivatives():
    """A micrograph split between batches gets the same gradient and block."""
    groups, _, images = _data()
    whole = AstigmatismRefiner(_model(groups), images, 2 * VOXEL, batchsize=N)
    split = AstigmatismRefiner(_model(groups), images, 2 * VOXEL, batchsize=5)
    split._weight = whole._weight
    for a, b in zip(whole._derivatives()[1:], split._derivatives()[1:], strict=True):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3 * float(a.abs().max()))


def test_the_prior_shrinks_the_corrections():
    groups, _, images = _data()
    sizes = []
    for tau in (None, (5.0, 5.0), (0.001, 0.001)):
        model = _model(groups)
        refiner = AstigmatismRefiner(model, images, 2 * VOXEL)
        for _ in range(8):
            refiner.step(tau)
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
