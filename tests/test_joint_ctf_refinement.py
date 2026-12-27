"""
`specter refine ctf` with exposure-group terms, alone and with astigmatism.

Particles are simulated through known corrections of both, with noise, so the
fit has a truth to be compared with.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from specter.config import CTFRefinementConfig
from specter.ghostbuster import Reconstructor
from specter.ghostbuster._joint_ctf_refinement import (
    GroupPrior,
    JointCTFRefiner,
    shared_prior,
)
from specter.imaging import CTF, Poses
from specter.settings import Propagation

BOX, VOXEL, DOSE = 32, 1.5, 1600.0
EXPOSURES, MICROGRAPHS, PER_MICROGRAPH = 3, 4, 8
N = EXPOSURES * MICROGRAPHS * PER_MICROGRAPH
FINEST = 2 * VOXEL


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


def _groups() -> tuple[torch.Tensor, torch.Tensor]:
    micrograph = torch.arange(EXPOSURES * MICROGRAPHS).repeat_interleave(PER_MICROGRAPH)
    return micrograph, micrograph // MICROGRAPHS


def _model(scattering_model: str = "rytov", recorded: float = 0.0) -> Reconstructor:
    poses = Poses.random(N, shift=1.0, seed=0)
    ctf = dict(
        CTF.from_values(
            torch.linspace(4000.0, 9000.0, N),
            astigmatism=torch.full((N,), 300.0),
            astigmatism_angle=torch.linspace(0.0, 90.0, N),
            cs=2.7,
        ).params
    )
    for name in ("tiltx", "tilty"):
        ctf[name] = torch.full((N,), recorded * 1e-3)
    for name in ("trefoil1", "trefoil2"):
        ctf[name] = torch.full((N,), recorded * FINEST**3)
    for name in (f"tetrafoil{i}" for i in range(1, 5)):
        ctf[name] = torch.full((N,), recorded * FINEST**4)
    return Reconstructor(
        _volume(),
        VOXEL,
        poses.quaternions,
        poses.shifts,
        ctf,
        300.0,
        DOSE,
        propagation=Propagation(scattering_model=scattering_model),
        ctf_groups=_groups()[0],
        micro_batchsize=None,
    )


def _refiner(images: torch.Tensor, **options: object) -> JointCTFRefiner:
    model = _model(
        str(options.pop("scattering_model", "rytov")),
        float(options.pop("recorded", 0.0)),  # type: ignore[arg-type]
    )
    return JointCTFRefiner(model, images, _groups()[1], FINEST, **options)  # type: ignore[arg-type]


def _data(
    size: float = 1.0,
    noise: float = 0.2,
    scattering_model: str = "rytov",
    shared: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True astigmatism (Å) and aberrations (rad), and images made with them."""
    g = torch.Generator().manual_seed(1)
    astigmatism = 60.0 * torch.randn(EXPOSURES * MICROGRAPHS, 2, generator=g)
    aberrations = size * (torch.rand(EXPOSURES, 10, generator=g) - 0.5) + 0.5 * size
    if shared is not None:
        astigmatism, aberrations = 0 * astigmatism, shared.expand(EXPOSURES, 10)
    maker = _refiner(torch.zeros(N, BOX, BOX), scattering_model=scattering_model)
    maker.offset.copy_(astigmatism)
    maker.aberrations.copy_(aberrations[:, :8] * maker.unit[2:10])
    maker.shift.copy_(aberrations[:, 8:] * maker.unit[10:])
    idx = torch.arange(N)
    with torch.no_grad():
        wave = maker.model.exit_waves(idx)
        clean = torch.fft.ifft2(maker._predict(wave, idx, torch.zeros(12))).real
    level = DOSE * VOXEL**2
    clean = clean + level
    images = clean + noise * level**0.5 * torch.randn(clean.shape, generator=g)
    return astigmatism, aberrations, images


def test_both_are_recovered_together() -> None:
    astigmatism, aberrations, images = _data()
    refiner = _refiner(images)
    result, found = refiner.refine_groups(max_iterations=12, tolerance=1e-3)
    variance = found.aberrations_variance
    assert result.unconverged == 0
    error = refiner.values() - aberrations
    assert float((error.square() / variance).mean()) < 3
    assert float(error.abs().max()) < 0.25
    found = refiner.offset
    r = torch.corrcoef(torch.stack([found.ravel(), astigmatism.ravel()]))[0, 1]
    assert float(r) > 0.9


@pytest.mark.parametrize(
    "scattering_model", ["rytov", "projection", "firstborn", "ctf", "multislice"]
)
def test_the_derivatives_follow_the_forward_model(scattering_model: str) -> None:
    """Forward-mode responses give the gradient backpropagation takes."""
    _, _, images = _data(scattering_model=scattering_model)
    refiner = _refiner(images, scattering_model=scattering_model)
    idx = torch.arange(24)
    with torch.no_grad():
        waves = refiner.model.exit_waves(idx)
        _, gradient, _ = refiner._equations(waves, idx)
    change = torch.zeros(12, requires_grad=True)
    residual = refiner._data(idx) - refiner._predict(waves, idx, change)
    loss = ((residual.real**2 + residual.imag**2) * refiner._weight).sum()
    (expected,) = torch.autograd.grad(loss, change)
    assert bool((expected != 0).all())
    torch.testing.assert_close(
        gradient.sum(0).float(),
        expected,
        rtol=2e-3,
        atol=2e-3 * float(expected.abs().max()),
    )


def test_large_shared_errors_are_found_from_zero() -> None:
    """
    Terms recorded as exactly zero still move, and reach errors of radians.

    The micrographs carry no astigmatism error here: the shared fit leaves
    astigmatism alone, and secondary astigmatism would take it up.
    """
    truth = torch.tensor([6.0, -5.0, 0.6, -0.5, 0.4, -0.4, 0.5, -0.3, 0.7, -1.0])
    _, _, images = _data(shared=truth)
    refiner = _refiner(images)
    assert bool((refiner.recorded == 0).all())
    refiner.refine_shared()
    torch.testing.assert_close(
        refiner.values(), truth.double().expand(EXPOSURES, 10), atol=0.2, rtol=0
    )


def test_the_prior_holds_groups_at_its_mean() -> None:
    _, _, images = _data()
    refiner = _refiner(images)
    mean = torch.full((10,), 0.2)
    prior = GroupPrior(mean, 1e-6 * torch.eye(10))
    held = GroupPrior(refiner.recorded_astigmatism.mean(0), 1e-8 * torch.eye(2))
    refiner.refine_groups(astigmatism_prior=held, prior=prior)
    torch.testing.assert_close(
        refiner.values(), mean.double().expand(EXPOSURES, 10), atol=5e-3, rtol=0
    )
    torch.testing.assert_close(
        refiner.astigmatism_values(),
        held.mean.expand(len(refiner.offset), 2),
        atol=5e-3,
        rtol=0,
    )


def _true_values(refiner: JointCTFRefiner, astigmatism: torch.Tensor) -> torch.Tensor:
    """The micrographs' true astigmatism vectors, from corrections to `_model`'s."""
    own = astigmatism.double() / refiner.unit[:2]
    turned = (refiner._axes @ own[..., None])[..., 0]
    return refiner.recorded_astigmatism + turned


def test_terms_left_out_keep_their_recorded_values() -> None:
    """And the terms refined reach the values that a fit with them known gives."""
    _, aberrations, images = _data()
    refiner = _refiner(images, terms=("beam_tilt", "tetrafoil"), recorded=0.4)
    before = refiner.values()
    refiner.refine_groups(max_iterations=12, tolerance=1e-3)
    held = [2, 3]
    assert refiner.free == [0, 1, 4, 5, 6, 7, 8, 9]
    torch.testing.assert_close(refiner.values()[:, held], before[:, held])
    moved = (refiner.values() - before)[:, refiner.free].abs().amax(0)
    assert float(moved.min()) > 0.01


def test_the_gain_tells_true_values_from_wrong_ones() -> None:
    astigmatism, aberrations, images = _data()
    refiner = _refiner(images)
    before = refiner.values()
    known = torch.ones(N, dtype=torch.bool)
    true, wrong = (_true_values(refiner, s * astigmatism) for s in (1, -1))
    assert float(refiner.gain(true, aberrations, known).mean()) > 0
    assert float(refiner.gain(wrong, -aberrations, known).mean()) < 0
    torch.testing.assert_close(refiner.values(), before)


def test_values_do_not_depend_on_what_was_recorded() -> None:
    """
    Two fits of the same images from different recorded values agree in total.

    The halves of a refined file start from different values, and are compared.
    """
    _, _, images = _data()
    model = _model(recorded=0.3)
    g = torch.Generator().manual_seed(5)
    turn = (20 * torch.randn(EXPOSURES * MICROGRAPHS, generator=g))[_groups()[0]]
    model.dfang += turn
    shift = torch.tensor([0.2, -0.1]).expand(N, 2)
    model.translations -= shift  # as the .cs reader applies a recorded shift
    exposure = _groups()[1]
    other = JointCTFRefiner(model, images, exposure, FINEST, image_shift=shift)
    first = _refiner(images)
    assert float((other.recorded - first.recorded).abs().min()) > 0.05
    found = [
        r.refine_groups(max_iterations=40, tolerance=1e-5, fresh=3)[1]
        for r in (first, other)
    ]
    for a, b in (
        (first.values(), other.values()),
        (first.astigmatism_values(), other.astigmatism_values()),
        (found[0].aberrations, found[1].aberrations),
        (found[0].astigmatism, found[1].astigmatism),
    ):
        torch.testing.assert_close(a, b, atol=0.03, rtol=0)


def test_recorded_values_can_be_forgotten() -> None:
    refiner = _refiner(_data()[2], recorded=0.4)
    refiner.forget_recorded()
    assert 0 < float(refiner.values()[:, :8].abs().max()) < 1e-3


def test_leaving_astigmatism_out_leaves_it_alone() -> None:
    _, _, images = _data()
    refiner = _refiner(images, astigmatism=False)
    refiner.refine_groups()
    assert bool((refiner.offset == 0).all())
    assert float(refiner.values().abs().max()) > 0.1


def test_batching_does_not_change_the_result() -> None:
    """Also when an exposure group fills several batches."""
    _, _, images = _data()
    whole, split = _refiner(images, batchsize=N), _refiner(images, batchsize=7)
    split._weight = whole._weight
    for refiner in (whole, split):
        refiner.refine_groups(max_iterations=12, tolerance=1e-4)
    torch.testing.assert_close(whole.values(), split.values(), atol=5e-3, rtol=0)


def test_reused_responses_reach_the_same_answer() -> None:
    _, _, images = _data()
    once, always = _refiner(images), _refiner(images)
    once.refine_groups(max_iterations=30, tolerance=1e-4)
    always.refine_groups(max_iterations=30, tolerance=1e-4, fresh=30)
    again = always.values().clone()
    always.refine_groups(max_iterations=5, tolerance=1e-4, fresh=0)
    torch.testing.assert_close(always.values(), again, atol=1e-3, rtol=0)
    torch.testing.assert_close(once.values(), always.values(), atol=5e-3, rtol=0)


def test_the_sampled_matrix_stands_for_every_particle() -> None:
    """Its sum over a micrograph is near that of all of them, and unbiased."""
    refiner = _refiner(_data()[2])
    idx = torch.arange(N)
    with torch.no_grad():
        full = refiner._equations(refiner.model.exit_waves(idx), idx)[2].sum(0)
        sampled = refiner._matrix(idx)
    used = sampled.abs().sum((1, 2)) > 0
    assert int(used.sum()) == EXPOSURES * MICROGRAPHS * PER_MICROGRAPH // 4
    ratio = sampled.sum(0).diagonal() / full.diagonal()
    assert float((ratio - 1).abs().max()) < 0.3


def test_a_micrograph_in_two_exposure_groups_is_refused() -> None:
    with pytest.raises(ValueError, match="one exposure group"):
        JointCTFRefiner(_model(), torch.zeros(N, BOX, BOX), torch.arange(N) % 2, FINEST)


def test_the_prior_is_the_spread_the_halves_share() -> None:
    g = torch.Generator().manual_seed(0)
    width = torch.linspace(0.1, 1.0, 10).double()
    real = torch.randn(20000, 10, generator=g).double() * width + 3
    a = real + 0.5 * torch.randn(20000, 10, generator=g)
    b = real + 0.5 * torch.randn(20000, 10, generator=g)
    prior, r = shared_prior(a, b, torch.full_like(a, 0.25), torch.full_like(a, 0.25))
    torch.testing.assert_close(
        prior.covariance.diagonal().sqrt(), width, atol=0.05, rtol=0.05
    )
    torch.testing.assert_close(
        prior.mean, torch.full((10,), 3.0).double(), atol=0.03, rtol=0
    )
    assert float(r[0]) < 0.1 < 0.7 < float(r[-1])


def test_written_aberrations_are_read_back(tmp_path: Path) -> None:
    """`write_aberrations_to_dataset` inverts the reader."""
    from cryosparc.dataset import Dataset

    from specter.io import extract_parameters_from_csfile, write_aberrations_to_dataset

    n = 6
    g = np.random.default_rng(0)
    source = {
        "uid": np.arange(n, dtype=np.uint64),
        "blob/psize_A": np.full(n, 1.0, np.float32),
        "alignments3D/split": np.zeros(n, np.uint32),
        "alignments3D/shift": g.normal(size=(n, 2)).astype(np.float32),
        "alignments3D/psize_A": np.full(n, 1.0, np.float32),
        "alignments3D/pose": g.normal(size=(n, 3)).astype(np.float32),
        "alignments3D/alpha": np.ones(n, np.float32),
        "ctf/cs_mm": np.full(n, 2.7, np.float32),
        "ctf/df1_A": np.full(n, 9000.0, np.float32),
        "ctf/df2_A": np.full(n, 9000.0, np.float32),
        "ctf/df_angle_rad": np.zeros(n, np.float32),
        "ctf/amp_contrast": np.full(n, 0.1, np.float32),
        "ctf/accel_kv": np.full(n, 300.0, np.float32),
        "ctf/phase_shift_rad": np.zeros(n, np.float32),
        "ctf/tilt_A": g.normal(size=(n, 2), scale=5e3).astype(np.float32),
        "ctf/shift_A": np.zeros((n, 2), np.float32),
        "ctf/trefoil_A": g.normal(size=(n, 2), scale=500).astype(np.float32),
        "ctf/tetra_A": g.normal(size=(n, 4), scale=1e4).astype(np.float32),
        "ctf/anisomag": np.zeros((n, 4), np.float32),
    }
    path = tmp_path / "a.cs"
    Dataset(allocate=source).save(str(path))
    before = extract_parameters_from_csfile(str(path))
    dataset = Dataset.load(str(path))
    for column in ("ctf/tilt_A", "ctf/trefoil_A", "ctf/tetra_A"):
        dataset[column][:] = 0
    move = np.tile([0.3, -0.2], (n, 1))
    write_aberrations_to_dataset(dataset, np.arange(n), before[5], move)
    for column in ("ctf/tilt_A", "ctf/trefoil_A", "ctf/tetra_A"):
        np.testing.assert_allclose(dataset[column], source[column], rtol=1e-4)
    np.testing.assert_allclose(dataset["ctf/shift_A"], move, atol=1e-6)


def _write_dataset(tmp_path: Path, **columns: np.ndarray) -> CTFRefinementConfig:
    import roma
    from cryosparc.dataset import Dataset

    from specter.io import write_mrc

    astigmatism, aberrations, images = _data()
    model, (micrograph, exposure) = _model(), _groups()
    params, level = model.ctf_params, DOSE * VOXEL**2
    ones = np.ones(N, np.float32)
    source: dict[str, np.ndarray] = {
        "uid": np.arange(N, dtype=np.uint64) + 7,
        "blob/path": np.array(["in.mrcs"] * N),
        "blob/idx": np.arange(N, dtype=np.uint32),
        "blob/psize_A": VOXEL * ones,
        "blob/sign": ones,
        "motion/path": np.array([f"m{int(g)}.npy" for g in micrograph]),
        "alignments3D/split": (np.arange(N) % 2).astype(np.uint32),
        "alignments3D/shift": (model.translations / VOXEL).numpy(),
        "alignments3D/psize_A": VOXEL * ones,
        "alignments3D/pose": roma.unitquat_to_rotvec(model.rotations).numpy(),
        "alignments3D/alpha": ones,
        "ctf/exp_group_id": exposure.numpy().astype(np.uint32),
        "ctf/cs_mm": 2.7 * ones,
        "ctf/df1_A": params["dfu"].numpy(),
        "ctf/df2_A": params["dfv"].numpy(),
        "ctf/df_angle_rad": np.deg2rad(params["dfang"].numpy()),
        "ctf/amp_contrast": 0 * ones,
        "ctf/accel_kv": 300 * ones,
        "ctf/tilt_A": np.zeros((N, 2), np.float32),
        "ctf/shift_A": np.zeros((N, 2), np.float32),
        "ctf/trefoil_A": np.zeros((N, 2), np.float32),
        "ctf/phase_shift_rad": 0 * ones,
        "ctf/tetra_A": np.zeros((N, 4), np.float32),
        "ctf/anisomag": np.zeros((N, 4), np.float32),
    }
    source |= columns
    Dataset(allocate=source).save(str(tmp_path / "in.cs"))
    write_mrc(str(tmp_path / "in.mrcs"), (images - level) / level**0.5, VOXEL)
    for half in "AB":
        write_mrc(str(tmp_path / f"{half}.mrc"), _volume(), VOXEL)
    return CTFRefinementConfig(
        cs_path=str(tmp_path / "in.cs"),
        images_path=str(tmp_path / "in.mrcs"),
        map_A=str(tmp_path / "A.mrc"),
        map_B=str(tmp_path / "B.mrc"),
        dose=DOSE,
        max_resolution=FINEST,
        beam_tilt=True,
        trefoil=True,
        tetrafoil=True,
        device="cpu",
        output_dir=str(tmp_path / "out"),
        project="p",
    )


COLUMNS = {
    "astigmatism": {"ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad"},
    "beam_tilt": {"ctf/tilt_A", "ctf/shift_A"},
    "trefoil": {"ctf/trefoil_A"},
    "tetrafoil": {"ctf/tetra_A"},
}


@pytest.mark.parametrize(
    "terms",
    [
        tuple(COLUMNS),
        tuple(COLUMNS)[1:],
        ("beam_tilt",),
        ("astigmatism", "tetrafoil"),
        ("trefoil",),
    ],
    ids="+".join,
)
def test_the_command_writes_a_refined_csfile(
    tmp_path: Path, terms: tuple[str, ...]
) -> None:
    """Only the selected terms' columns change, and unseen particles gain."""
    import json

    from cryosparc.dataset import Dataset

    from specter.pipelines import run_ctf_refinement

    config = _write_dataset(tmp_path)
    for term in COLUMNS:
        setattr(config, term, term in terms)
    out = run_ctf_refinement(config)
    before, after = Dataset.load(config.cs_path), Dataset.load(str(out))
    changed = {f for f in before.fields() if not np.array_equal(before[f], after[f])}
    assert changed == set().union(*(COLUMNS[term] for term in terms))
    results = json.loads((out.parent / "job.json").read_text())
    results = results.get("results") or results["params"]["results"]
    assert min(results["unseen_gain_per_particle"]) > 0
    if "beam_tilt" not in terms:
        return
    _, truth, _ = _data()
    unit = 1 / (2 * np.pi / FINEST)
    expected = truth[:, 8:].numpy()[_groups()[1].numpy()] * unit
    assert np.abs(after["ctf/shift_A"] - expected).max() < 0.1


def _as_star(config: CTFRefinementConfig) -> CTFRefinementConfig:
    """The same run from a RELION file."""
    import mrcfile

    from specter.io import convert_csfile_to_starfile, write_mrc

    path = str(config.cs_path).replace(".cs", ".star")
    convert_csfile_to_starfile(str(config.cs_path), path, symmetry="C1")
    # A .star file records no data sign: RELION's stacks are inverted.
    stack = path.replace(".star", "_inverted.mrcs")
    with mrcfile.open(config.images_path) as mrc:
        write_mrc(stack, torch.from_numpy(-mrc.data), VOXEL)
    return dataclasses.replace(config, cs_path=None, star_path=path, images_path=stack)


@pytest.mark.parametrize("exposure_terms", [False, True])
def test_a_starfile_refines_to_what_the_csfile_does(
    tmp_path: Path, exposure_terms: bool
) -> None:
    """Values, half-sets, groups and the written file, and a second round on it."""
    from specter.io import extract_particle_parameters, particle_ctf_groups
    from specter.pipelines import run_ctf_refinement

    config = _write_dataset(tmp_path)
    config.beam_tilt = config.trefoil = config.tetrafoil = exposure_terms
    star = _as_star(config)
    out = [run_ctf_refinement(c) for c in (config, star)]
    assert [p.name for p in out] == ["particles.cs", "particles.star"]
    a, b = (extract_particle_parameters(p) for p in out)
    unit = {"tilt": 1e-6, "tref": 0.1, "tetr": 0.3, "dfan": 0.5}
    for name in a.ctf_params:
        torch.testing.assert_close(
            a.ctf_params[name],
            b.ctf_params[name],
            rtol=1e-4,
            atol=unit.get(name[:4], 0.5),
            msg=name,
        )
    torch.testing.assert_close(
        a.translations_angstrom, b.translations_angstrom, atol=1e-2, rtol=0
    )
    assert np.array_equal(
        particle_ctf_groups(out[0], "exposure_group"),
        particle_ctf_groups(out[1], "exposure_group"),
    )
    again = run_ctf_refinement(dataclasses.replace(star, star_path=str(out[1])))
    c = extract_particle_parameters(again)
    torch.testing.assert_close(
        c.ctf_params["dfu"], b.ctf_params["dfu"], atol=8.0, rtol=0
    )


def test_one_particle_file_is_needed(tmp_path: Path) -> None:
    from specter.config import validate_config

    config = _write_dataset(tmp_path)
    for changes, message in (
        ({"cs_path": None}, "neither is"),
        ({"star_path": config.cs_path}, "both are"),
        ({"cs_path": None, "star_path": config.cs_path}, "must be a .star file"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_config(dataclasses.replace(config, **changes))


def test_nothing_to_refine_is_an_error(tmp_path: Path) -> None:
    from specter.pipelines import run_ctf_refinement

    config = _write_dataset(tmp_path)
    for term in COLUMNS:
        setattr(config, term, False)
    with pytest.raises(ValueError, match="nothing to refine"):
        run_ctf_refinement(config)


def _unboxed(output: str) -> str:
    """An error panel's text on one line, whatever width it was wrapped to."""
    return " ".join(output.replace("│", " ").split())


def _drop(config: CTFRefinementConfig, *columns: str) -> None:
    from cryosparc.dataset import Dataset

    dataset = Dataset.load(config.cs_path)
    dataset.drop_fields(list(columns))
    dataset.save(config.cs_path)


def test_missing_exposure_groups_warn(tmp_path: Path) -> None:
    from specter.pipelines._joint_ctf_refinement import particle_groups

    one = np.zeros(N, np.uint32)
    config = _write_dataset(tmp_path, **{"ctf/exp_group_id": one})
    with pytest.warns(UserWarning, match="in one exposure group"):
        particle_groups(config)
    with pytest.warns(UserWarning, match="--astigmatism false first"):
        particle_groups(config)
    _drop(config, "ctf/exp_group_id")
    with pytest.warns(UserWarning, match="has no exposure groups"):
        micrograph, exposure = particle_groups(config)
    assert len(np.unique(exposure)) == 1
    assert len(np.unique(micrograph)) == EXPOSURES * MICROGRAPHS


@pytest.mark.parametrize("beam_tilt", [False, True])
def test_missing_micrographs_are_an_error_with_advice(
    tmp_path: Path, beam_tilt: bool
) -> None:
    """At the command line, before the images are read, and without a traceback."""
    from click.testing import CliRunner

    from specter.cli.refine import build_refine_group

    config = _write_dataset(tmp_path)
    _drop(config, "motion/path")
    flags = ["ctf", "--device", "cpu", "--output_dir", str(tmp_path / "out")]
    for name in ("cs_path", "images_path", "map_A", "map_B", "dose", "max_resolution"):
        flags += [f"--{name}", str(getattr(config, name))]
    flags += ["--beam_tilt"] * beam_tilt
    result = CliRunner().invoke(build_refine_group(), flags)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "--ctf_groups exposure_group" in _unboxed(result.output)
    assert not (tmp_path / "out").exists()

    _drop(config, "ctf/exp_group_id")
    result = CliRunner().invoke(build_refine_group(), flags)
    assert "--astigmatism false" in _unboxed(result.output)
