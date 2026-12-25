"""
CryoSPARC ``.cs`` to RELION ``.star`` metadata conversion.

Reads the raw CryoSPARC columns rather than going through
:func:`~specter.io.extract_parameters_from_csfile`, which folds beam shift
*and* the real-space anisotropic-magnification correction into the particle
shifts for specter's own forward model. The magnification matrix travels to
RELION in the optics block, so pre-applying it here as well would make RELION
count it twice.

Conventions, and where each is pinned
-------------------------------------
Origins
    CryoSPARC's ``alignments3D/shift`` (px) times ``alignments3D/psize_A``
    equals RELION's ``rlnOriginXAngst`` with no sign flip: both readers in
    this package land their shifts in the same internal slot untransformed
    (``_cryosparc.py`` and ``_relion.py``), and that slot is documented in
    terms of ``rlnOriginXAngst`` in
    :func:`~specter.rotations.translations_angstrom_to_torch`.
Beam shift
    RELION has no beam-shift column because it does not need one: an image
    shift and an origin offset are the same operation. ``ctf/shift_A`` folds
    into the origin losslessly; only its provenance is lost.
Beam tilt
    ``ctf/tilt_A`` is an Angstrom-scale coefficient with ``chi = -2*pi *
    lambda^2 * tilt_A * k^3 * cos(theta)``. specter parameterises the same
    term as ``sin(tilt)`` with a ``2*pi*Cs*lambda^2`` prefactor (see
    :func:`specter.aberrations._functions.beamtilt`), so the angle is
    ``arcsin(tilt_A / Cs)``. RELION's angle has the opposite sign: it
    multiplies an image's transform by ``exp(+i phase)`` where CryoSPARC and
    specter apply ``exp(-i chi)``, with ``phase`` and ``chi`` the same
    function of the angle. The even terms need no flip, since they enter the
    transfer function itself. RELION stores milliradians, and since version
    3.1 reads them from the optics block alone: in the particles block they
    are silently ignored.
Trefoil and tetrafoil
    RELION writes them as coefficients of Zernike polynomials evaluated at the
    frequency in 1/Å, with no normalisation to a maximum resolution, so
    CryoSPARC's terms convert exactly (`_odd_zernike`, `_even_zernike`).
    RELION's angle runs from the image's x axis. Trefoil is odd, so its sign
    flips as the beam tilt's does.

The signs were settled on data: on EMPIAR-13202 (100 kV, large aberrations) a
RELION 5.0.1 map of 12,000 converted particles agrees with CryoSPARC's at an
FSC of 0.99 between 4 and 3 Å, against -0.18 with the odd terms unflipped, and
flipping any one term lowers the agreement.
Anisotropic magnification
    CryoSPARC and RELION both define the matrix in Fourier space, so the
    conversion is the identity offset alone -- CryoSPARC stores ``M - I``,
    RELION stores ``M``. No inverse and no transpose: those belong to the
    Fourier-to-real-space change of frame that ``_cryosparc.py`` performs for
    ghostbuster, and they have no place in a format conversion.
"""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np
import pandas as pd
import roma
import starfile
import torch
from cryosparc.dataset import Dataset
from rich.console import Console

from ..constants import energy_to_wavelength
from ._asymmetric_unit import (
    find_pose_symmetry,
    relion_symmetry_name,
    to_relion_asymmetric_unit,
)

_console = Console()

# Optics values that define a RELION optics group. Particles sharing all of
# them are pooled into one row of the optics block.
_OPTICS_COLUMNS = (
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnImagePixelSize",
    "rlnImageSize",
    "rlnImageDimensionality",
)


def _has(dataset: Any, key: str) -> bool:
    """Whether ``dataset`` carries ``key``, without assuming its API."""
    try:
        dataset[key]
    except (KeyError, ValueError, TypeError):
        return False
    return True


def _fields(dataset: Any) -> list[str]:
    """Column names of a ``Dataset`` or of a plain mapping."""
    fields = getattr(dataset, "fields", None)
    return list(fields()) if callable(fields) else list(dataset)


def _merge_passthrough(dataset: Any, passthrough: Any) -> dict[str, Any]:
    """
    Combine a particles ``.cs`` with its passthrough file.

    CryoSPARC splits a restack (and several other jobs) across two files:
    the particles ``.cs`` carries the image address, the passthrough carries
    the pose and CTF that came in from upstream. Neither alone has what a
    ``.star`` needs. They are joined on ``uid`` rather than row order, which
    the two files are not obliged to share.
    """
    main_uid = np.asarray(dataset["uid"])
    other_uid = np.asarray(passthrough["uid"])

    sorter = np.argsort(other_uid)
    pos = np.searchsorted(other_uid, main_uid, sorter=sorter)
    order = sorter[np.clip(pos, 0, len(other_uid) - 1)]
    if len(other_uid) != len(main_uid) or not np.array_equal(
        other_uid[order], main_uid
    ):
        raise KeyError(
            "The passthrough file does not describe the same particles as the "
            "particles file: their uid columns do not match. Pass the "
            "passthrough that belongs to this job."
        )

    merged = {key: dataset[key] for key in _fields(dataset)}
    for key in _fields(passthrough):
        if key not in merged:
            merged[key] = np.asarray(passthrough[key])[order]
    return merged


def _find_passthrough(csfile_path: str) -> str | None:
    """
    The ``*_passthrough_particles.cs`` sitting beside a particles ``.cs``.

    CryoSPARC writes the pair into the same job directory under a fixed
    suffix, so the companion can be found rather than asked for. Returns
    None when there is no candidate; raises when there are several, since
    picking one silently could pair a file with the wrong job's poses.
    """
    directory = os.path.dirname(os.path.abspath(csfile_path))
    candidates = sorted(
        glob.glob(os.path.join(directory, "*_passthrough_particles.cs"))
    )
    if not candidates:
        return None
    if len(candidates) > 1:
        names = ", ".join(os.path.basename(c) for c in candidates)
        raise KeyError(
            f"{directory} holds more than one passthrough file ({names}). "
            "Name the one belonging to this job explicitly rather than "
            "risking a pairing with another job's poses."
        )
    return candidates[0]


def _as_str_array(values: Any) -> list[str]:
    """CryoSPARC stores paths as bytes; RELION wants text."""
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _euler_degrees(pose: np.ndarray, symmetry: str = "C1") -> np.ndarray:
    """
    ``alignments3D/pose`` (Rodrigues rotvec) to RELION ZYZ Euler degrees.

    Under a ``symmetry`` each pose becomes its equivalent inside RELION's
    asymmetric unit (`to_relion_asymmetric_unit`).
    """
    R = roma.rotvec_to_rotmat(torch.as_tensor(pose, dtype=torch.float64))
    R = to_relion_asymmetric_unit(R, symmetry)
    return roma.rotmat_to_euler("ZYZ", R, degrees=True).numpy()


def _zernike_text(columns: np.ndarray) -> list[str]:
    """Rows of coefficients as RELION writes a vector: ``[a,b,c]``."""
    return ["[" + ",".join(f"{v:.8g}" for v in row) + "]" for row in columns]


def _odd_zernike(trefoil_a: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """
    ``ctf/trefoil_A`` as ``rlnOddZernike``, shape (N, 6).

    RELION's order is (n, m) = (1, -1), (1, 1), (3, -3), (3, -1), (3, 1),
    (3, 3); the beam tilt is added to the coefficients when it is read, so
    only the (3, +-3) terms, ``k^3 sin(3 phi)`` and ``k^3 cos(3 phi)``, are set.
    """
    scale = 2 * np.pi / 3 * wavelength**2
    out = np.zeros((len(trefoil_a), 6))
    out[:, 5] = scale * trefoil_a[:, 0]
    out[:, 2] = scale * trefoil_a[:, 1]
    return out


def _even_zernike(tetra_a: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """
    ``ctf/tetra_A`` as ``rlnEvenZernike``, shape (N, 9).

    RELION's order is (0, 0), (2, -2), (2, 0), (2, 2), (4, -4), (4, -2),
    (4, 0), (4, 2), (4, 4). A pure fourth-power two-fold term is
    ``k^4 cos(2 phi) = (Z(4, 2) + 3 Z(2, 2)) / 4``, and sines likewise.
    """
    scale = np.pi / 2 * wavelength**3
    out = np.zeros((len(tetra_a), 9))
    cos2, sin2 = 4 * scale * tetra_a[:, 0], 4 * scale * tetra_a[:, 1]
    out[:, 7], out[:, 3] = cos2 / 4, 3 * cos2 / 4
    out[:, 5], out[:, 1] = sin2 / 4, 3 * sin2 / 4
    out[:, 8] = scale * tetra_a[:, 2]
    out[:, 4] = scale * tetra_a[:, 3]
    return out


def _optics_per_particle(dataset: Any, n: int) -> pd.DataFrame:
    """The optics values of each particle, before grouping."""
    columns: dict[str, Any] = {
        "rlnVoltage": np.asarray(dataset["ctf/accel_kv"], dtype=np.float64),
        # Millimetres in both formats.
        "rlnSphericalAberration": np.asarray(dataset["ctf/cs_mm"], dtype=np.float64),
        "rlnAmplitudeContrast": np.asarray(
            dataset["ctf/amp_contrast"], dtype=np.float64
        ),
        "rlnImagePixelSize": np.asarray(
            dataset["alignments3D/psize_A"], dtype=np.float64
        ),
    }
    if _has(dataset, "blob/shape"):
        columns["rlnImageSize"] = np.asarray(dataset["blob/shape"])[:, 0].astype(int)
    columns["rlnImageDimensionality"] = np.full(n, 2, dtype=int)

    # ctf/anisomag holds M - I, flattened row-major. All-zero means isotropic,
    # in which case the columns are left out rather than written as identity.
    if _has(dataset, "ctf/anisomag"):
        aniso = np.asarray(dataset["ctf/anisomag"], dtype=np.float64).reshape(n, 4)
        if not np.allclose(aniso, 0.0):
            magmat = aniso + np.array([1.0, 0.0, 0.0, 1.0])
            for i, name in enumerate(("00", "01", "10", "11")):
                columns[f"rlnMagMat{name}"] = magmat[:, i]

    if _has(dataset, "ctf/tilt_A"):
        cs_angstrom = columns["rlnSphericalAberration"] * 1e7
        tilt = np.asarray(dataset["ctf/tilt_A"], dtype=np.float64)
        tilt_mrad = -np.arcsin(tilt / cs_angstrom[:, None]) * 1e3
        columns["rlnBeamTiltX"] = tilt_mrad[:, 0]
        columns["rlnBeamTiltY"] = tilt_mrad[:, 1]

    voltages, which = np.unique(columns["rlnVoltage"], return_inverse=True)
    wavelength = np.array([float(energy_to_wavelength(float(v))) for v in voltages])[
        which.reshape(-1)
    ]
    for key, label, convert in (
        ("ctf/trefoil_A", "rlnOddZernike", _odd_zernike),
        ("ctf/tetra_A", "rlnEvenZernike", _even_zernike),
    ):
        if _has(dataset, key) and not np.allclose(dataset[key], 0.0):
            values = np.asarray(dataset[key], dtype=np.float64)
            # One row of text per distinct value: the text is what groups them.
            unique, inverse = np.unique(
                np.c_[values, wavelength], axis=0, return_inverse=True
            )
            text = _zernike_text(convert(unique[:, :-1], unique[:, -1]))
            columns[label] = [text[i] for i in inverse.reshape(-1)]

    return pd.DataFrame(columns)


def _group_optics(per_particle: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Collapse per-particle optics to unique rows, numbered from 1 in order of
    first appearance, and return the group each particle belongs to.
    """
    optics = per_particle.drop_duplicates().reset_index(drop=True)
    optics.insert(0, "rlnOpticsGroup", np.arange(1, len(optics) + 1))
    merged = per_particle.merge(
        optics, on=list(per_particle.columns), how="left", sort=False
    )
    return optics, merged["rlnOpticsGroup"].to_numpy()


def _particles_table(
    dataset: Any,
    n: int,
    group_ids: np.ndarray,
    image_prefix: str | None = None,
    image_basename: bool = False,
    symmetry: str = "C1",
) -> pd.DataFrame:
    """Per-particle pose, CTF and image-address columns; ``symmetry`` as RELION names it."""
    psize = np.asarray(dataset["alignments3D/psize_A"], dtype=np.float64)
    shift_px = np.asarray(dataset["alignments3D/shift"], dtype=np.float64)
    origins = shift_px * psize[:, None]
    if _has(dataset, "ctf/shift_A"):
        origins = origins - np.asarray(dataset["ctf/shift_A"], dtype=np.float64)

    euler = _euler_degrees(np.asarray(dataset["alignments3D/pose"]), symmetry)
    idx = np.asarray(dataset["blob/idx"], dtype=np.int64)
    paths = _as_str_array(dataset["blob/path"])
    # Stripping before prefixing so the two compose into a full relocation.
    if image_basename:
        paths = [os.path.basename(p) for p in paths]
    if image_prefix is not None:
        # blob/path is relative to the CryoSPARC project directory, so a
        # bare conversion only resolves for a reader started there.
        paths = [os.path.join(image_prefix, p) for p in paths]

    columns: dict[str, Any] = {
        # CryoSPARC addresses images by (path, idx) with idx 0-based; RELION
        # uses a 1-based "index@stack" string.
        "rlnImageName": [f"{i + 1:06d}@{p}" for i, p in zip(idx, paths)],
        "rlnOpticsGroup": group_ids,
        "rlnAngleRot": euler[:, 0],
        "rlnAngleTilt": euler[:, 1],
        "rlnAnglePsi": euler[:, 2],
        "rlnOriginXAngst": origins[:, 0],
        "rlnOriginYAngst": origins[:, 1],
        "rlnDefocusU": np.asarray(dataset["ctf/df1_A"], dtype=np.float64),
        "rlnDefocusV": np.asarray(dataset["ctf/df2_A"], dtype=np.float64),
        "rlnDefocusAngle": np.degrees(
            np.asarray(dataset["ctf/df_angle_rad"], dtype=np.float64)
        ),
    }

    if _has(dataset, "ctf/phase_shift_rad"):
        columns["rlnPhaseShift"] = np.degrees(
            np.asarray(dataset["ctf/phase_shift_rad"], dtype=np.float64)
        )

    if _has(dataset, "alignments3D/alpha"):
        columns["rlnCtfScalefactor"] = np.asarray(
            dataset["alignments3D/alpha"], dtype=np.float64
        )

    if _has(dataset, "alignments3D/split"):
        # CryoSPARC labels half-sets 0/1, RELION 1/2.
        columns["rlnRandomSubset"] = (
            np.asarray(dataset["alignments3D/split"], dtype=np.int64) + 1
        )

    # RELION groups particles by this name (its per-micrograph CTF refinement
    # and polishing need it). Reference-based motion correction writes one
    # motion file per micrograph, which names the micrograph where an export
    # carries no location.
    for key in ("micrograph_blob/path", "location/micrograph_path", "motion/path"):
        if _has(dataset, key):
            columns["rlnMicrographName"] = _as_str_array(dataset[key])
            break

    return pd.DataFrame(columns)


def _relion_symmetry(csfile_path: str, symmetry: str | None) -> str:
    """
    The group to move the poses under, in RELION's name; reports the choice.

    ``"C1"``, which leaves the poses alone, when none was given or found.
    """
    source = "as given"
    if symmetry is None:
        found = find_pose_symmetry(csfile_path)
        if found is None:
            _console.print(
                "  [yellow]symmetry unknown[/yellow]: no CryoSPARC job.json leads to "
                "the refinement. The poses are written as they are.\n"
                "  If the structure is symmetric, pass --symmetry: a local search in "
                "RELION otherwise goes wrong without an error."
            )
            return "C1"
        if found.distinct:
            _console.print(
                f"  poses written as they are: {found.distinct} ({found.job})"
            )
            return "C1"
        symmetry, source = found.symmetry, f"from {found.job}"
        try:
            relion_symmetry_name(symmetry)
        except ValueError:
            _console.print(
                f"  [yellow]symmetry {symmetry} ({source}) is not one RELION's "
                "asymmetric unit is known for[/yellow]; the poses are written as they are."
            )
            return "C1"
    name = relion_symmetry_name(symmetry)
    if name == "C1":
        _console.print(f"  symmetry C1 ({source}): poses written as they are")
        return name
    turned = name[0] == "D" and int(name[1:]) % 2 == 1
    _console.print(
        f"  symmetry {symmetry} ({source}): poses moved to RELION's equivalent "
        f"copies; use --sym {name} there"
        + (
            "\n  the map turns by 90 degrees about z, to RELION's 2-fold axis"
            if turned
            else ""
        )
    )
    return name


def convert_csfile_to_starfile(
    csfile_path: str,
    star_path: str,
    passthrough_path: str | None = None,
    image_prefix: str | None = None,
    image_basename: bool = False,
    overwrite: bool = True,
    symmetry: str | None = None,
) -> None:
    """
    Convert a CryoSPARC particle ``.cs`` file to a RELION 3.1 ``.star`` file.

    Metadata only: no image stack is read, copied or rewritten.
    ``rlnImageName`` points at the ``.mrcs`` files the ``.cs`` already
    references, addressing each row by its own ``blob/idx`` so that a stack
    whose row order differs from the metadata's is still described correctly.

    Parameters
    ----------
    csfile_path : str
        Path to the CryoSPARC particle ``.cs`` file.
    star_path : str
        Path of the ``.star`` file to write. A single file holding two data
        blocks, ``optics`` and ``particles``.
    passthrough_path : str, optional
        Path to the job's ``*_passthrough_particles.cs``. Several job types
        -- restack among them -- split their output, leaving the image
        address in the particles file and the pose and CTF in the
        passthrough. Give both and they are joined on ``uid``. Default is
        None, which converts a complete ``.cs`` from itself alone and
        otherwise looks for a single ``*_passthrough_particles.cs`` beside
        it, naming the one it uses. Several candidates raise rather than
        risk pairing with another job's poses.
    image_prefix : str, optional
        Prepended to each ``blob/path``. CryoSPARC records image paths
        relative to the project directory (``J423/restack/batch_0.mrc``), so
        without this the ``.star`` only resolves for a reader started in
        that directory. Pass the project directory to get absolute paths.
        Default is None, which writes the paths through unchanged.
    image_basename : bool, optional
        Reduce each image path to its filename, dropping the directory.
        CryoSPARC's particle importer takes the stack directory as its own
        parameter and resolves images by filename within it, so the stored
        directory is noise there. Applied before ``image_prefix``, so the
        two compose into a full relocation. Default is False.
    overwrite : bool, optional
        Overwrite ``star_path`` if it exists. Default is True.
    symmetry : str, optional
        The structure's symmetry, named as CryoSPARC names it (``"I"``,
        ``"D7"``, ``"C4"``). Each pose is written as the equivalent one inside
        the asymmetric unit RELION samples, without which a local search in
        RELION starts at a wrong in-plane angle and reports no error; for Dn
        with n odd the map's frame also turns by 90 degrees about z, from
        CryoSPARC's axes to RELION's. Default None finds it in the
        ``job.json`` files of the CryoSPARC project the ``.cs`` file lies in,
        and says on screen what was found. ``"C1"`` writes the poses as they are.

    Notes
    -----
    Every CTF term, the pose, the half-set labels and the per-particle scale
    factor are preserved. Beam tilt, trefoil, tetrafoil and anisotropic
    magnification are written to the optics block, the only place RELION
    reads them from, so particles that differ in any of them fall into
    different optics groups.
    """
    required = ("alignments3D/pose", "alignments3D/shift", "alignments3D/psize_A")

    dataset: Any = Dataset.load(csfile_path)
    if passthrough_path is None and any(not _has(dataset, k) for k in required):
        # Only as a recovery, never on the happy path: a .cs that already has
        # everything is converted from itself alone, whatever sits beside it.
        passthrough_path = _find_passthrough(csfile_path)
        if passthrough_path is not None:
            _console.print(
                f"  using passthrough [cyan]{os.path.basename(passthrough_path)}[/cyan]"
            )
    if passthrough_path is not None:
        dataset = _merge_passthrough(dataset, Dataset.load(passthrough_path))

    missing = [key for key in required if not _has(dataset, key)]
    if not _has(dataset, "blob/idx"):
        missing.append("blob/idx")
    if missing:
        raise KeyError(
            f"{csfile_path} is missing required column(s): {', '.join(missing)}. "
            "A particle .cs file from a refinement job is expected, either "
            "carrying these columns itself or with its "
            "*_passthrough_particles.cs beside it."
        )

    n = len(np.asarray(dataset["alignments3D/psize_A"]))
    optics, group_ids = _group_optics(_optics_per_particle(dataset, n))
    particles = _particles_table(
        dataset,
        n,
        group_ids,
        image_prefix,
        image_basename,
        _relion_symmetry(csfile_path, symmetry),
    )

    starfile.write(
        {"optics": optics, "particles": particles}, star_path, overwrite=overwrite
    )
