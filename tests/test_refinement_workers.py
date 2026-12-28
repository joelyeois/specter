"""
Refinements over any number of devices: how particles are dealt out, how the
processes' answers are put together, and that the result does not depend on it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from specter.io import extract_particle_parameters
from specter.pipelines import _halves


def test_shares_keep_groups_whole_and_are_even() -> None:
    g = np.random.default_rng(0)
    groups = g.permutation(np.repeat(np.arange(40), g.integers(5, 60, 40)))
    for count in (1, 3, 4):
        shares = _halves.deal(groups, count)
        assert len(shares) == count
        assert np.array_equal(np.sort(np.concatenate(shares)), np.arange(len(groups)))
        found = [set(groups[places]) for places in shares]
        assert sum(map(len, found)) == 40
        sizes = [len(places) for places in shares]
        assert max(sizes) - min(sizes) < 60
        assert all(np.all(np.diff(places) > 0) for places in shares)


def test_no_share_is_empty() -> None:
    assert [len(s) for s in _halves.deal(np.array([5, 5, 9]), 4)] == [2, 1]


def test_an_odd_pool_gives_a_the_extra_device() -> None:
    assert _halves.half_devices(["0", "1", "2"]) == (["0", "2"], ["1"])
    assert _halves.half_devices(["0"]) == (["0"], ["0"])


def test_answers_are_merged_by_kind() -> None:
    merged = _halves._merged(
        [
            {"a": np.array([1.0]), "b": np.zeros((1, 2))},
            {"a": np.array([2.0, 3.0]), "b": np.ones((2, 2))},
        ]
    )
    assert merged["a"].tolist() == [1.0, 2.0, 3.0] and merged["b"].shape == (3, 2)
    stage = {"stage": "s", "seconds": 2.0, "unconverged": 1, "iterations": 2.0}
    other = {"stage": "s", "seconds": 5.0, "unconverged": 2, "iterations": 4.0}
    assert _halves._merged([[stage], [other]]) == [
        {"stage": "s", "seconds": 5.0, "unconverged": 3, "iterations": 3.0}
    ]


@pytest.fixture
def two_devices_a_half(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_halves, "half_devices", lambda pool: (["cpu"] * 2,) * 2)


def _compare(one: Path, many: Path) -> None:
    a, b = extract_particle_parameters(one), extract_particle_parameters(many)
    # Each process measures the noise on its own particles, here two dozen; the
    # corrections themselves are of tens of Angstrom.
    size = {
        "dfu": 3.0,
        "dfv": 3.0,
        "dfang": 0.5,
        "tilt": 1e-5,
        "tref": 0.3,
        "tetr": 3.0,
    }
    for name, value in a.ctf_params.items():
        difference = (value - b.ctf_params[name]).abs().max()
        allowed = size.get(name, size.get(name[:4], 1.0))
        assert float(difference) <= allowed, name
    assert float((a.translations_angstrom - b.translations_angstrom).abs().max()) < 0.03
    assert float((a.rotations * b.rotations).sum(1).abs().min()) > 1 - 1e-4


@pytest.mark.parametrize("exposure_terms", [False, True])
def test_refining_the_ctf_does_not_depend_on_the_devices(
    tmp_path: Path, exposure_terms: bool, request: pytest.FixtureRequest
) -> None:
    from specter.pipelines import run_ctf_refinement
    from test_joint_ctf_refinement import _write_dataset

    config = _write_dataset(tmp_path)
    config.beam_tilt = config.trefoil = config.tetrafoil = exposure_terms
    one = run_ctf_refinement(replace(config, output_dir=str(tmp_path / "one")))
    request.getfixturevalue("two_devices_a_half")
    many = run_ctf_refinement(replace(config, output_dir=str(tmp_path / "many")))
    _compare(one, many)
    first, second = (np.load(p.parent / "corrections.npz") for p in (one, many))
    assert all(len(first[k]) == len(second[k]) for k in first)


def test_refining_poses_does_not_depend_on_the_devices(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    from specter.pipelines import run_pose_refinement
    from test_pose_refinement_command import _write_dataset

    config = _write_dataset(tmp_path)
    one = run_pose_refinement(replace(config, output_dir=str(tmp_path / "one")))
    request.getfixturevalue("two_devices_a_half")
    many = run_pose_refinement(replace(config, output_dir=str(tmp_path / "many")))
    _compare(one, many)


@pytest.mark.usefixtures("two_devices_a_half")
def test_a_failing_process_is_named(tmp_path: Path) -> None:
    from specter.pipelines import run_ctf_refinement
    from test_ctf_refinement_command import _write_dataset

    config, _ = _write_dataset(tmp_path)
    config.max_resolution = 25.0  # coarser than the 20 A the band starts at
    with pytest.raises(RuntimeError, match="half A1 failed"):
        run_ctf_refinement(config)


@pytest.mark.usefixtures("two_devices_a_half")
def test_devices_without_a_group_are_named(tmp_path: Path) -> None:
    from specter.pipelines import run_ctf_refinement
    from test_joint_ctf_refinement import N, _write_dataset

    config = _write_dataset(tmp_path, **{"ctf/exp_group_id": np.zeros(N, np.uint32)})
    config.beam_tilt = True
    with pytest.warns(UserWarning, match="1 of its 2 devices are not used"):
        run_ctf_refinement(config)
