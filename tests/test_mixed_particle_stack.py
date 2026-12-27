"""
Particle stacks made of several structures.

The images are held to those of the stacks each structure makes alone: the
same particle, under the same seed, must come out the same whatever else is in
the stack. Neighbours are the exception by design, and are tested apart.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pytest
import starfile
import torch

from specter.config import ParticleStackConfig, particle_structures
from specter.crowding import CrowdWithDuplicates, MixedCrowd
from specter.imaging import Exposure, Poses, Specimen
from specter.pipelines import run_particle_stack
from specter.pipelines._particles import _assign_structures
from specter.random_seed import seeded_rng

BOX, VOXEL = 32, 4.0


def _write_pdb(path: Path, atoms: np.ndarray) -> str:
    lines = [
        f"ATOM  {i + 1:5d}  C   ALA A{i % 999 + 1:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C  "
        for i, (x, y, z) in enumerate(atoms)
    ]
    path.write_text("\n".join([*lines, "TER", "END", ""]))
    return str(path)


@pytest.fixture()
def models(tmp_path: Path) -> dict[str, str]:
    """A core with a second subunit beside it, the core alone, and a stranger."""
    rng = np.random.default_rng(0)
    away = np.array([210.0, -95.0, 60.0])  # as deposited, far from the origin
    core = rng.normal(size=(300, 3)) * [9, 7, 6] + away
    subunit = rng.normal(size=(150, 3)) * 5 + away + [26, 0, 0]
    return {
        "whole": _write_pdb(tmp_path / "whole.pdb", np.concatenate([core, subunit])),
        "core": _write_pdb(tmp_path / "core.pdb", core),
        "stranger": _write_pdb(tmp_path / "stranger.pdb", core[:200] - 500),
    }


def _run(tmp_path: Path, name: str, **settings: Any) -> tuple[np.ndarray, Any]:
    config = ParticleStackConfig(
        **{
            **dict(
                n_pixels=BOX,
                pixel_size=VOXEL,
                n_particles=10,
                scattering_factors="kirkland",
                scattering_model="multislice",
                ice_model="none",
                detector_model="none",
                normalize_particles=False,
                assembly=False,
                device="cpu",
                batchsize=3,
                output_dir=str(tmp_path / name),
                filename="p",
                seed=3,
            ),
            **settings,
        }
    )
    run_particle_stack(config)
    with mrcfile.open(tmp_path / name / "p.mrcs") as mrc:
        images = np.array(mrc.data)
    return images, starfile.read(tmp_path / name / "p.star")["particles"]


DRESSINGS: dict[str, dict[str, Any]] = {
    "bare": {},
    "surface": dict(scattering_model="firstborn"),
    "ice": dict(ice_model="random"),
    "damaged": dict(
        ice_model="random", dose_envelope=True, dose_envelope_target="specimen"
    ),
}


@pytest.mark.parametrize("dressing", DRESSINGS)
def test_a_particle_does_not_depend_on_what_else_is_in_the_stack(
    tmp_path: Path, models: dict[str, str], dressing: str
):
    # Neighbours, which are of both kinds in the mixture, are on by default.
    settings = DRESSINGS[dressing] | dict(crowd_min_distance=0.0)
    mixed, table = _run(
        tmp_path,
        "mixed",
        pdb_source=[models["whole"], models["core"]],
        pdb_fractions=[0.6, 0.4],
        pdb_frame="separate",  # as each structure is placed on its own
        **settings,
    )
    classes = table["rlnClassNumber"].to_numpy()
    assert np.bincount(classes).tolist() == [0, 6, 4]
    whole, alone = _run(tmp_path, "whole", pdb_source=models["whole"], **settings)
    assert "rlnClassNumber" not in alone
    same = classes == 1
    core, _ = _run(tmp_path, "core_only", pdb_source=models["core"], **settings)
    np.testing.assert_array_equal(mixed[same], whole[same])
    np.testing.assert_array_equal(mixed[~same], core[~same])
    assert not np.array_equal(whole[~same], core[~same])
    for column in ("rlnAngleRot", "rlnOriginXAngst", "rlnDefocusU"):
        np.testing.assert_array_equal(table[column], alone[column])
    key = json.loads((tmp_path / "mixed" / "p_structures.json").read_text())
    assert [s["particles"] for s in key["structures"]] == [6, 4]
    assert [s["rlnClassNumber"] for s in key["structures"]] == [1, 2]


@pytest.mark.parametrize("batchsize", [1, 7])
def test_batching_does_not_change_a_mixed_stack(
    tmp_path: Path, models: dict[str, str], batchsize: int
):
    source = f"{models['whole']},{models['core']}"
    settings = dict(crowd_min_distance=70.0, save_clean_exitwaves=True)
    first, table = _run(tmp_path, "a", pdb_source=source, **settings)
    again, other = _run(
        tmp_path, "b", pdb_source=source, batchsize=batchsize, **settings
    )
    np.testing.assert_allclose(first, again, rtol=1e-5, atol=1e-3)
    assert table["rlnClassNumber"].equals(other["rlnClassNumber"])


def test_worker_processes_make_the_stack_one_makes(
    tmp_path: Path, models: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    """Each worker has a share of the particles, of whichever structures fall in it."""
    from specter.pipelines import _particles

    # Noiseless: pytest's thread cap is not the workers', which moves the last
    # bit of an FFT, and one count that rounds the other way shifts the noise
    # stream of its whole image.
    settings = dict(pdb_source=[models["whole"], models["core"]], noise_model="none")
    alone, table = _run(tmp_path, "one", **settings)
    generate = _particles._ParticleRun.generate
    monkeypatch.setattr(
        _particles._ParticleRun,
        "generate",
        lambda run, start, stop, device, batchsize, progress: (
            _particles._generate_sharded(
                run, ("cpu", "cpu"), batchsize, str(tmp_path / "shards")
            )
        ),
    )
    shared, other = _run(tmp_path, "two", **settings)
    monkeypatch.setattr(_particles._ParticleRun, "generate", generate)
    np.testing.assert_allclose(alone, shared, rtol=1e-5)
    assert table["rlnClassNumber"].equals(other["rlnClassNumber"])


def test_a_shared_frame_keeps_the_common_part_in_place(
    tmp_path: Path, models: dict[str, str]
):
    """The core of both maps coincides; centred apart, it is moved in one."""
    maps = {}
    for frame in ("shared", "separate"):
        _run(
            tmp_path,
            frame,
            pdb_source=[models["whole"], models["core"]],
            pdb_frame=frame,
            n_particles=2,
        )
        maps[frame] = [
            np.array(mrcfile.open(tmp_path / frame / f"p_structure_{k}.mrc").data)
            for k in (1, 2)
        ]
    whole, core = maps["shared"]
    # What the whole has beyond the core is the subunit: nowhere negative.
    assert (whole - core).min() > -0.02 * whole.max()
    whole, core = maps["separate"]
    assert (whole - core).min() < -0.2 * whole.max()


def test_a_structure_outside_the_box_is_refused(tmp_path: Path, models: dict[str, str]):
    sources = [models["whole"], models["stranger"]]
    with pytest.raises(ValueError, match="pdb_frame to 'separate'"):
        _run(tmp_path, "far", pdb_source=sources)
    images, _ = _run(tmp_path, "own", pdb_source=sources, pdb_frame="separate")
    assert images.shape == (10, BOX, BOX)


def test_shares_are_exact_and_leave_the_order_random():
    labels = _assign_structures(1000, [0.7, 0.2, 0.1], seed=5)
    assert torch.bincount(labels).tolist() == [700, 200, 100]
    assert torch.equal(labels, _assign_structures(1000, [0.7, 0.2, 0.1], seed=5))
    assert not torch.equal(labels, _assign_structures(1000, [0.7, 0.2, 0.1], seed=6))
    assert 0.55 < (labels[:200] == 0).double().mean() < 0.85
    # No particle is lost to rounding.
    assert len(_assign_structures(7, [1 / 3] * 3, seed=0)) == 7


def test_sources_and_shares(tmp_path: Path):
    def read(**settings: Any) -> tuple[list[str], list[float]]:
        return particle_structures(ParticleStackConfig(**settings))

    assert read(pdb_source="6bdf") == (["6bdf"], [1.0])
    assert read(pdb_source="6bdf, 1mbo") == (["6bdf", "1mbo"], [0.5, 0.5])
    assert read(pdb_source=["a", "b"], pdb_fractions="0.25,0.75")[1] == [0.25, 0.75]
    odd = tmp_path / "a,b.pdb"
    odd.touch()
    assert read(pdb_source=str(odd))[0] == [str(odd)]
    for settings, message in (
        (dict(pdb_source="a,,b"), "empty source"),
        (dict(pdb_source="a,b", pdb_fractions="1"), "1 value"),
        (dict(pdb_source="a,b", pdb_fractions="0.5,0.4"), "sum to 1"),
        (dict(pdb_source="a,b", pdb_fractions="1,0"), "greater than 0"),
        (dict(pdb_source="a,b", pdb_fractions="half,half"), "must be numbers"),
    ):
        with pytest.raises(ValueError, match=message):
            read(**settings)


def _crowd(V: torch.Tensor) -> CrowdWithDuplicates:
    return CrowdWithDuplicates(V, VOXEL, 40.0, nxy_out=48, nz_out=40)


def _blob(at: float, width: float) -> torch.Tensor:
    axis = torch.arange(24, dtype=torch.float32) - 12
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.exp(-((x - at) ** 2 + y**2 + z**2) / width)


def test_a_mixed_crowd_places_its_copies_as_a_plain_one_does():
    a, b = _blob(2, 6.0), _blob(-3, 3.0)
    canvas = torch.zeros(40, 48, 48)

    def stamped(crowd: Any) -> torch.Tensor:
        with seeded_rng(11):
            return crowd(into=canvas.clone())

    plain_a, plain_b = stamped(_crowd(a)), stamped(_crowd(b))
    # One structure under two names is that structure.
    twice = stamped(MixedCrowd([_crowd(a), _crowd(a)], [0.3, 0.7]))
    torch.testing.assert_close(twice, plain_a, atol=1e-5, rtol=0)
    # All of one kind is a plain crowd of it.
    only_b = stamped(MixedCrowd([_crowd(a), _crowd(b)], [0.0, 1.0]))
    torch.testing.assert_close(only_b, plain_b, atol=1e-5, rtol=0)
    # A mixture has some of each: its total density lies between theirs.
    mixed = stamped(MixedCrowd([_crowd(a), _crowd(b)], [0.5, 0.5]))
    low, high = sorted((float(plain_a.sum()), float(plain_b.sum())))
    assert low < float(mixed.sum()) < high


def test_a_mixed_crowd_draws_its_shares():
    crowds = [_crowd(_blob(0, 4.0)), _crowd(_blob(0, 4.0))]
    mixed = MixedCrowd(crowds, [0.25, 0.75])
    counts = np.zeros(2)
    with seeded_rng(0):
        for _ in range(40):
            for k, own in enumerate(mixed.placements() or []):
                counts[k] += 0 if own is None else len(own[2])
    assert counts.sum() > 300
    assert abs(counts[0] / counts.sum() - 0.25) < 0.07


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("ice", [False, True])
def test_every_imaging_path_mixes_the_neighbours(damaged: bool, ice: bool):
    """
    With one structure under two names the images are a plain crowd's, through
    the whole-volume, streamed and filtered-field paths alike; with two they
    are not.
    """
    V = torch.nn.functional.pad(5 * _blob(2, 6.0), (4,) * 6)
    W = torch.nn.functional.pad(9 * _blob(-3, 3.0), (4,) * 6)
    poses = Poses.random(3, shift=2.0, seed=0)
    exposure = Exposure(30.0)
    bare, other = (Specimen(v, VOXEL, molecular_mass=5e4) for v in (V, W))

    def image(kinds: Any, scattering_model: str) -> torch.Tensor:
        specimen = bare.crowd(min_distance=60.0, kinds=kinds)
        if ice:
            specimen = specimen.solvate(model="random")
        if damaged:
            specimen = specimen.damage()
        return specimen.scatter(
            poses,
            voltage=300.0,
            exposure=exposure,
            seed=4,
            scattering_model=scattering_model,
        ).array

    for model in ("multislice", "firstborn"):
        plain = image((), model)
        same = image([(bare, 0.5), (Specimen(V.clone(), VOXEL), 0.5)], model)
        torch.testing.assert_close(same, plain, atol=1e-4, rtol=0)
        mixed = image([(bare, 0.5), (other, 0.5)], model)
        assert (mixed - plain).abs().max() > 1e-2


def test_neighbours_need_the_templates_box():
    bare = Specimen(torch.zeros(16, 16, 16), VOXEL)
    with pytest.raises(ValueError, match="box and voxel size"):
        bare.crowd(
            min_distance=20.0, kinds=[(Specimen(torch.zeros(8, 8, 8), VOXEL), 1.0)]
        )
