"""
Symmetric poses in the form RELION expects, and where CryoSPARC records a symmetry.

A particle of a symmetric structure has as many equivalent poses as the group
has rotations, all predicting the same image. RELION samples view directions
in one asymmetric unit only. Its local searches take a pose from outside that
unit to the equivalent direction inside, but keep the pose's own in-plane
angle, which belongs to another copy: the search starts in the wrong place,
no error is raised, and the resolution stops short (measured on EMPIAR-10551:
97% of the particles, 3.2 A where the data reach 1.6 A). CryoSPARC records any
of the equivalent poses, so they are moved here before RELION reads them.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..symmetries import get_rotation_matrices

_PHI2 = ((1 + math.sqrt(5)) / 2) ** 2
_PHI = (1 + math.sqrt(5)) / 2

#: Corners of RELION's asymmetric unit of view directions, each a symmetry axis.
#: Read off the directions RELION 5.0.1 samples for each group.
_TRIANGLES: dict[str, list[tuple[float, float, float]]] = {
    "T": [
        (0, 0, 1),
        (-math.sqrt(2 / 3), math.sqrt(2) / 3, 1 / 3),
        (0, 2 * math.sqrt(2) / 3, -1 / 3),
    ],
    "O": [(0, 0, 1), (-1, 1, 1), (1, 1, 1)],
    "I1": [(-_PHI, 0, 1), (-_PHI, 0, -1), (-_PHI2, 1, 0)],
    "I2": [(1, 0, _PHI), (-1, 0, _PHI), (0, 1, _PHI2)],
}

#: What CryoSPARC calls a group, as RELION does. CryoSPARC's "I" is RELION's
#: I1 (measured on two capsids), not the I2 that `specter.symmetries` takes it for.
_RELION_NAMES = {"I": "I1", "I1": "I1", "I2": "I2", "O": "O", "T": "T"}

#: Turn about z that takes CryoSPARC's D(odd) frame, a 2-fold axis on y, to
#: RELION's, a 2-fold axis on x. An even group has both.
_QUARTER_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def relion_symmetry_name(symmetry: str) -> str:
    """
    RELION's ``--sym`` for a group named as CryoSPARC names it.

    Parameters
    ----------
    symmetry : str
        ``Cn``, ``Dn``, ``T``, ``O``, ``I``, ``I1`` or ``I2``, in any case.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        For anything else.
    """
    name = symmetry.strip().upper()
    if name in _RELION_NAMES:
        return _RELION_NAMES[name]
    if name[:1] in ("C", "D") and name[1:].isdigit() and int(name[1:]) > 0:
        # D1 is a 2-fold axis on its own, which RELION has no such name for.
        if name != "D1":
            return f"{name[0]}{int(name[1:])}"
    raise ValueError(
        f"unknown symmetry {symmetry!r}: expected Cn, Dn, T, O, I, I1 or I2."
    )


def _is_odd_dihedral(name: str) -> bool:
    return name[0] == "D" and int(name[1:]) % 2 == 1


def _operators(name: str) -> np.ndarray:
    """The group's rotations in RELION's setting, shape (n, 3, 3)."""
    rotations = get_rotation_matrices(name, return_affine=False).double().numpy()
    if name[0] == "D":
        rotations = _QUARTER_TURN @ rotations @ _QUARTER_TURN.T
    # The matrices come in single precision; restore them to rotations.
    u, _, vt = np.linalg.svd(rotations)
    return u @ vt


def _boundaries(name: str) -> np.ndarray:
    """Inward unit normals of the planes bounding the asymmetric unit, (k, 3)."""
    if name in _TRIANGLES:
        corners = np.array(_TRIANGLES[name], dtype=np.float64)
        corners /= np.linalg.norm(corners, axis=1, keepdims=True)
        normals = np.cross(corners, np.roll(corners, -1, axis=0))
        normals *= np.sign(normals @ corners.sum(0))[:, None]
    else:
        half = math.pi / int(name[1:])
        # rlnAngleRot within `half` of 0 for Cn, and of 90 degrees for Dn.
        centre = math.pi / 2 if name[0] == "D" else 0.0
        low, high = centre - half, centre + half
        rows = [
            (-math.sin(low), math.cos(low), 0.0),
            (math.sin(high), -math.cos(high), 0.0),
        ]
        if name[0] == "D":
            rows.append((0.0, 0.0, 1.0))
        normals = np.array(rows)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def to_relion_asymmetric_unit(rotations: torch.Tensor, name: str) -> torch.Tensor:
    """
    Each pose replaced by its equivalent inside RELION's asymmetric unit.

    Parameters
    ----------
    rotations : torch.Tensor
        CryoSPARC poses as rotation matrices, shape (N, 3, 3): RELION's Euler
        angles are their ZYZ angles and the view direction is their third column.
    name : str
        From `relion_symmetry_name`.

    Returns
    -------
    torch.Tensor
        Rotation matrices, shape (N, 3, 3), float64. They predict the images
        `rotations` predicts of a map with the symmetry. For Dn with n odd
        that map is CryoSPARC's turned by 90 degrees about z, where RELION's
        ``--sym`` expects it.
    """
    R = rotations.double().numpy()
    if name == "C1":
        return rotations.double()
    if _is_odd_dihedral(name):
        R = _QUARTER_TURN @ R
    operators = _operators(name)
    normals = _boundaries(name)
    out = np.empty_like(R)
    for start in range(0, len(R), 65536):
        block = R[start : start + 65536]
        views = np.einsum("sij,nj->nsi", operators, block[:, :, 2])
        # The copy deepest inside: exactly one is, except on a boundary.
        depth = (views @ normals.T).min(-1)
        out[start : start + 65536] = operators[depth.argmax(1)] @ block
    return torch.as_tensor(out)


@dataclass(frozen=True)
class PoseSymmetry:
    """
    The symmetry CryoSPARC refined a set of poses under.

    Attributes
    ----------
    symmetry : str
        As CryoSPARC names it; ``"C1"`` for none.
    job : str
        The job it was read from, e.g. ``"J55"``.
    distinct : str
        Why equivalent poses must be kept apart, or empty: a symmetry
        expansion or a symmetry relaxation gives each copy its own meaning.
    """

    symmetry: str
    job: str
    distinct: str = ""


def _read_job(directory: str) -> dict[str, Any] | None:
    try:
        with open(os.path.join(directory, "job.json")) as f:
            job = json.load(f)
    except (OSError, ValueError):
        return None
    return job if isinstance(job, dict) else None


def _job_type_and_parameters(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The type and set parameters, from a v5 job file (``spec``) or an older one."""
    spec = job.get("spec")
    if isinstance(spec, dict) and isinstance(spec.get("params"), dict):
        return str(spec.get("type") or ""), spec["params"]
    parameters = job.get("params_spec")
    parameters = parameters if isinstance(parameters, dict) else {}
    values = {
        k: v.get("value") if isinstance(v, dict) else v for k, v in parameters.items()
    }
    return str(job.get("type") or job.get("job_type") or ""), values


def _pose_sources(node: Any) -> list[str]:
    """The jobs a job file's inputs name as the source of ``alignments3D``."""
    found: list[str] = []
    if isinstance(node, dict):
        slot = node.get("slot_name") or node.get("name") or node.get("dtype")
        if slot == "alignments3D" and isinstance(node.get("job_uid"), str):
            found.append(node["job_uid"])
        for value in node.values():
            found += _pose_sources(value)
    elif isinstance(node, list):
        for value in node:
            found += _pose_sources(value)
    return found


def _sets_poses(job_type: str) -> bool:
    """Whether a job of this type aligns particles, rather than passing poses on."""
    aligns = "refine" in job_type or "abinit" in job_type
    return aligns and not job_type.startswith("ctf_refine")


def find_pose_symmetry(csfile_path: str) -> PoseSymmetry | None:
    """
    The symmetry a ``.cs`` file's poses were refined under, from the job files.

    The ``.cs`` file does not hold it. CryoSPARC keeps a ``job.json`` in each
    job's directory, with the job's parameters and the job each input came
    from, so the poses are followed back to the refinement that set them. A
    job that only passes poses on (a reconstruction, a downsampling) answers
    itself only when that refinement cannot be reached.

    Parameters
    ----------
    csfile_path : str
        The particle ``.cs`` file, in its CryoSPARC job directory.

    Returns
    -------
    PoseSymmetry or None
        None when the file is not in a job directory, or its history ends or
        divides before a symmetry is found.
    """
    directory = os.path.dirname(os.path.abspath(csfile_path))
    project = os.path.dirname(directory)
    seen: set[str] = set()
    fallback: PoseSymmetry | None = None
    while directory not in seen:
        seen.add(directory)
        job = _read_job(directory)
        if job is None:
            break
        name = os.path.basename(directory)
        job_type, parameters = _job_type_and_parameters(job)
        recorded = parameters.get("refine_symmetry")
        if job_type == "sym_expand":
            return PoseSymmetry("C1", name, "they are symmetry-expanded")
        if _sets_poses(job_type):
            # A parameter left at its default, C1, is not always written.
            relaxed = parameters.get("refine_relax_symmetry")
            if relaxed not in (None, "", "none"):
                return PoseSymmetry(
                    str(recorded or "C1"), name, "their symmetry was relaxed"
                )
            return PoseSymmetry(str(recorded or "C1"), name)
        if recorded and fallback is None:
            fallback = PoseSymmetry(str(recorded), name)
        spec = job.get("spec")
        inputs = spec.get("inputs") if isinstance(spec, dict) else None
        sources = _pose_sources(inputs if inputs else job.get("input_slot_groups"))
        parents = set(sources) or set(job.get("parents") or [])
        if len(parents) != 1:
            break
        directory = os.path.join(project, str(parents.pop()))
    return fallback
