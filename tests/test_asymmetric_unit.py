"""
Symmetric poses for RELION: the asymmetric unit, and finding the symmetry.

The wedges are held to directions RELION 5.0.1 itself sampled for each group,
the ones nearest the boundaries. The equivalence of the moved poses is held to
the images they predict.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import roma
import starfile
import torch

from specter.io import convert_csfile_to_starfile
from specter.io._asymmetric_unit import (
    PoseSymmetry,
    _boundaries,
    _operators,
    find_pose_symmetry,
    relion_symmetry_name,
    to_relion_asymmetric_unit,
)

#: (rlnAngleRot, rlnAngleTilt) of directions in RELION's own sampling, order 4,
#: closest to each boundary.
RELION_DIRECTIONS = {
    "C2": [(90.0, 106.96), (90.0, 73.04), (-90.0, 106.96), (-90.0, 73.04)],
    "C3": [(59.06, 48.19), (-59.06, 48.19), (59.06, 131.81), (-59.06, 131.81)],
    "C4": [(45.0, 57.2), (-45.0, 57.2), (45.0, 128.68), (-45.0, 128.68)],
    "C7": [(25.31, 48.19), (-25.31, 48.19), (25.31, 131.81), (-25.31, 131.81)],
    "D2": [(25.31, 90.0), (0.0, 82.82), (180.0, 82.82), (180.0, 51.32)],
    "D3": [(30.94, 48.19), (31.15, 38.74), (149.06, 48.19), (81.56, 90.0)],
    "D4": [(45.0, 67.98), (45.0, 51.32), (135.0, 77.98), (132.19, 90.0)],
    "D7": [(64.69, 48.19), (65.0, 26.55), (115.31, 48.19), (98.44, 90.0)],
    "T": [(149.06, 48.19), (92.81, 48.19), (98.44, 104.48), (126.56, 85.22)],
    "O": [(87.0, 45.01), (45.0, 45.01), (93.0, 45.01), (135.0, 8.78)],
    "I1": [(180.0, 117.28), (171.56, 109.47), (160.31, 90.0), (180.0, 62.72)],
    "I2": [(67.5, 17.61), (45.0, 2.92), (112.5, 17.61), (135.0, 2.92)],
}


def _directions(rot_tilt: np.ndarray) -> np.ndarray:
    rot, tilt = np.radians(rot_tilt).T
    return np.stack(
        [np.sin(tilt) * np.cos(rot), np.sin(tilt) * np.sin(rot), np.cos(tilt)], -1
    )


@pytest.mark.parametrize("name", RELION_DIRECTIONS)
def test_the_wedge_is_relions(name: str):
    """RELION's directions lie inside, and the wedge is one copy: no more, no less."""
    inside = _directions(np.array(RELION_DIRECTIONS[name])) @ _boundaries(name).T
    assert inside.min() > -1e-3
    views = np.random.default_rng(0).normal(size=(400, 3))
    views /= np.linalg.norm(views, axis=1, keepdims=True)
    copies = np.einsum("sij,nj->nsi", _operators(name), views)
    assert (((copies @ _boundaries(name).T).min(-1) > 0).sum(1) == 1).all()


@pytest.mark.parametrize("symmetry", ["C1", "C4", "D2", "D7", "T", "O", "I", "I2"])
def test_moved_poses_are_equivalent_and_inside(symmetry: str):
    name = relion_symmetry_name(symmetry)
    poses = roma.random_rotmat(200, dtype=torch.float64)
    moved = to_relion_asymmetric_unit(poses, name)
    if name == "C1":
        assert torch.equal(moved, poses)
        return
    assert ((moved[:, :, 2].numpy() @ _boundaries(name).T) > -1e-9).all()
    # Copies of one pose all become the same one.
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    frame = turn if name == "D7" else np.eye(3)
    ours = frame.T @ _operators(name) @ frame  # in CryoSPARC's axes
    pick = np.random.default_rng(1).integers(len(ours), size=len(poses))
    again = to_relion_asymmetric_unit(torch.as_tensor(ours[pick] @ poses.numpy()), name)
    assert torch.allclose(again, moved, atol=1e-6)
    # And each is an operator of the group (after the turn) times the pose.
    left = moved.numpy() @ poses.numpy().transpose(0, 2, 1) @ frame.T
    nearest = np.abs(left[:, None] - _operators(name)[None]).max((-2, -1)).min(1)
    assert nearest.max() < 1e-6


def test_an_odd_dihedral_map_is_turned_to_relions_axis():
    """CryoSPARC has a 2-fold axis on y, RELION on x: 90 degrees apart when n is odd."""
    two_fold_x = np.diag([1.0, -1.0, -1.0])
    for n in (2, 3, 4, 7):
        gap = np.abs(_operators(f"D{n}") - two_fold_x).max((1, 2)).min()
        assert gap < 1e-6


def test_names():
    assert relion_symmetry_name("i") == "I1"
    assert relion_symmetry_name("D7") == "D7"
    for bad in ("X", "D1", "C0", "I5", "C"):
        with pytest.raises(ValueError, match="unknown symmetry"):
            relion_symmetry_name(bad)


def _job(
    project: Path,
    uid: str,
    job_type: str,
    source: str | None = None,
    parents: list[str] | None = None,
    old: bool = False,
    **parameters: str,
) -> str:
    """A CryoSPARC job directory; ``source`` is the job its poses came from."""
    directory = project / uid
    directory.mkdir()
    if old:
        job = {
            "type": job_type,
            "params_spec": {k: {"value": v} for k, v in parameters.items()},
            "input_slot_groups": [
                {
                    "connections": [
                        {"slots": [{"slot_name": "alignments3D", "job_uid": source}]}
                    ]
                }
            ],
        }
    else:
        results = [
            {"name": "blob", "dtype": "blob", "job_uid": "J99"},
            {"name": "alignments3D", "dtype": "alignments3D", "job_uid": source},
        ]
        job = {
            "spec": {
                "type": job_type,
                "params": parameters,
                "inputs": {"particles": {"connections": [{"results": results}]}},
            }
        }
    if source is None:
        job["spec" if not old else "input_slot_groups"] = (
            {"type": job_type, "params": parameters, "inputs": {}} if not old else []
        )
    job["parents"] = parents or ([source] if source else [])
    (directory / "job.json").write_text(json.dumps(job))
    return str(directory / f"{uid}_particles.cs")


@pytest.mark.parametrize("old", [False, True])
def test_the_symmetry_is_followed_to_the_refinement(tmp_path: Path, old: bool):
    """Through jobs that pass poses on, by the poses' own source among the parents."""
    _job(tmp_path, "J1", "homo_refine_new", old=old, refine_symmetry="I")
    _job(tmp_path, "J2", "homo_refine_new", old=old, refine_symmetry="C4")
    _job(tmp_path, "J3", "ctf_refine_global", "J1", ["J2", "J1"], old=old)
    last = _job(tmp_path, "J4", "homo_reconstruct", "J3", old=old, refine_symmetry="C1")
    assert find_pose_symmetry(last) == PoseSymmetry("I", "J1")


def test_the_last_refinement_decides(tmp_path: Path):
    """A later refinement at the default, which CryoSPARC may not write, is C1."""
    _job(tmp_path, "J1", "homo_refine_new", refine_symmetry="O")
    last = _job(tmp_path, "J2", "new_local_refine", "J1")
    assert find_pose_symmetry(last) == PoseSymmetry("C1", "J2")


def test_copies_with_a_meaning_of_their_own_are_flagged(tmp_path: Path):
    _job(tmp_path, "J1", "homo_refine_new", refine_symmetry="D7")
    expanded = _job(tmp_path, "J2", "sym_expand", "J1")
    relaxed = _job(
        tmp_path,
        "J3",
        "homo_refine_new",
        "J1",
        refine_symmetry="D7",
        refine_relax_symmetry="marginalization",
    )
    for path in (expanded, relaxed):
        found = find_pose_symmetry(path)
        assert found is not None and found.distinct


def test_an_unreachable_history_is_not_guessed(tmp_path: Path):
    assert find_pose_symmetry(str(tmp_path / "particles.cs")) is None
    lost = _job(tmp_path, "J5", "downsample_particles", "J4")
    assert find_pose_symmetry(lost) is None
    split = _job(tmp_path, "J6", "restack_particles", parents=["J7", "J8"])
    assert find_pose_symmetry(split) is None
    # Nearest the poses, a reconstruction's own symmetry is better than nothing.
    alone = _job(tmp_path, "J9", "homo_reconstruct", "J4", refine_symmetry="O")
    assert find_pose_symmetry(alone) == PoseSymmetry("O", "J9")


def _write_csfile(path: str, poses: torch.Tensor) -> None:
    from cryosparc.dataset import Dataset

    n = len(poses)
    pair = np.zeros((n, 2), np.float32)
    columns = {
        "uid": np.arange(n, dtype=np.uint64),
        "blob/path": np.array(["J1/p.mrcs"] * n),
        "blob/idx": np.arange(n, dtype=np.uint32),
        "alignments3D/pose": roma.rotmat_to_rotvec(poses).float().numpy(),
        "alignments3D/shift": pair,
        "alignments3D/psize_A": np.full(n, 1.5, np.float32),
        "ctf/cs_mm": np.full(n, 2.7, np.float32),
        "ctf/accel_kv": np.full(n, 300.0, np.float32),
        "ctf/amp_contrast": np.full(n, 0.1, np.float32),
        "ctf/df1_A": np.full(n, 1e4, np.float32),
        "ctf/df2_A": np.full(n, 1e4, np.float32),
        "ctf/df_angle_rad": np.zeros(n, np.float32),
    }
    Dataset(allocate=columns).save(path)


def _written(star: Path) -> torch.Tensor:
    angles = starfile.read(star)["particles"][
        ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]
    ].to_numpy()
    return roma.euler_to_rotmat("ZYZ", torch.as_tensor(angles), degrees=True)


def test_conversion_moves_the_poses_by_itself(tmp_path: Path, capsys):
    poses = roma.random_rotmat(20, dtype=torch.float64)
    path = _job(tmp_path, "J1", "homo_refine_new", refine_symmetry="I")
    _write_csfile(path, poses)
    star = tmp_path / "out.star"
    convert_csfile_to_starfile(path, str(star))
    said = " ".join(capsys.readouterr().out.split())
    assert "symmetry I (from J1)" in said and "--sym I1" in said
    expected = to_relion_asymmetric_unit(poses, "I1")
    assert torch.allclose(_written(star), expected, atol=1e-4)
    # Told that there is none, it writes them as they are.
    convert_csfile_to_starfile(path, str(star), symmetry="C1")
    assert torch.allclose(_written(star), poses, atol=1e-4)


def test_an_unknown_symmetry_is_said_and_can_be_given(tmp_path: Path, capsys):
    poses = roma.random_rotmat(20, dtype=torch.float64)
    path = str(tmp_path / "particles.cs")
    _write_csfile(path, poses)
    star = tmp_path / "out.star"
    convert_csfile_to_starfile(path, str(star))
    said = " ".join(capsys.readouterr().out.split())
    assert "symmetry unknown" in said and "--symmetry" in said
    assert torch.allclose(_written(star), poses, atol=1e-4)
    convert_csfile_to_starfile(path, str(star), symmetry="O")
    assert torch.allclose(
        _written(star), to_relion_asymmetric_unit(poses, "O"), atol=1e-4
    )
    with pytest.raises(ValueError, match="unknown symmetry"):
        convert_csfile_to_starfile(path, str(star), symmetry="Q3")
