"""
Reads imaging parameters, poses and CTF terms from a CryoSPARC ``.cs``
file.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import roma
import torch
from cryosparc.dataset import Dataset
from .. import logger
from ..constants import energy_to_wavelength
from ._common import (
    ParticleParameters,
    _extract,
    _LoadedParameters,
    _uniform_scalar,
)


def _load_csfile_parameters(
    csfile_path: str,
    rotation_representation: Literal["quaternion", "rotvec"],
) -> _LoadedParameters:
    """Load and derive all per-particle imaging parameters from a .cs file, unfiltered.

    Returns
    -------
    tuple
        ``(voltage_kv, pixel_size, alpha, rotations, translations_angstrom, ctf_params,
        scale, anisomag, split)`` for every particle in the dataset.
    """
    dataset = Dataset.load(csfile_path)

    # extract translations. `alignments3D/shift` is in pixels of the grid the
    # ALIGNMENT was done on, so it must be scaled by the alignment's own pixel
    # size -- which is not necessarily the images'.
    translations_px = torch.as_tensor(dataset["alignments3D/shift"])
    alignment_psize = torch.as_tensor(dataset["alignments3D/psize_A"])
    translations_angstrom = translations_px * alignment_psize[..., None]

    # The pixel size to RENDER at is the images', `blob/psize_A`. These differ
    # whenever the refinement was run binned: a 2x-binned refinement records
    # alignments3D/psize_A = 2 * blob/psize_A, and taking the alignment value
    # renders the specimen at half the sampling into the same box -- a field of
    # view twice too wide, silently. Measured on EMPIAR-11377's J205
    # (alignments3D 1.462, images 0.731): every pair-by-pair pose correlation
    # collapsed to the shuffled level and the background noise floor came out
    # at 0.62 of the experiment's instead of 2.15.
    pixel_size = alignment_psize
    try:
        # Both a real `Dataset` and a plain mapping raise KeyError for a
        # missing column, so ask rather than sniffing for a `fields` method.
        image_psize: torch.Tensor | None = torch.as_tensor(dataset["blob/psize_A"])
    except KeyError:
        image_psize = None
    if image_psize is not None:
        if not torch.allclose(image_psize, alignment_psize):
            warnings.warn(
                f"{csfile_path}: the images are at "
                f"{float(image_psize.flatten()[0]):.4f} A/px "
                f"(blob/psize_A) but the alignment was done at "
                f"{float(alignment_psize.flatten()[0]):.4f} A/px "
                "(alignments3D/psize_A), i.e. a binned refinement. Rendering at "
                "the images' pixel size; shifts are still converted with the "
                "alignment's.",
                stacklevel=3,
            )
        pixel_size = image_psize
    else:
        # No `blob/psize_A` means this file cannot say what its images are
        # sampled at, and the alignment value is the only thing available --
        # which is exactly the case that bites, because a passthrough with no
        # blob columns is what a binned refinement emits. Say so rather than
        # proceeding silently; the caller can check the stack's own header.
        warnings.warn(
            f"{csfile_path}: no blob/psize_A, so the "
            f"pixel size is taken from alignments3D/psize_A "
            f"({float(alignment_psize.flatten()[0]):.4f} A/px). If the "
            "refinement was binned this is NOT the pixel size of the images; "
            "check it against the particle stack before rendering.",
            stacklevel=3,
        )

    pixel_size = _uniform_scalar(
        pixel_size,
        "blob/psize_A" if image_psize is not None else "alignments3D/psize_A",
        csfile_path,
    )

    # extract spherical aberration
    cs_mm = torch.as_tensor(dataset["ctf/cs_mm"])
    cs_angstrom = cs_mm * 1e7

    # extract defocus
    dfang_rad = torch.as_tensor(dataset["ctf/df_angle_rad"])
    dfang_deg = dfang_rad / torch.pi * 180
    dfu_angstrom = torch.as_tensor(dataset["ctf/df1_A"])
    dfv_angstrom = torch.as_tensor(dataset["ctf/df2_A"])

    # extract amplitude contrast
    alpha = _uniform_scalar(
        torch.as_tensor(dataset["ctf/amp_contrast"]), "ctf/amp_contrast", csfile_path
    )

    # extract voltage
    voltage_kv = _uniform_scalar(
        torch.as_tensor(dataset["ctf/accel_kv"]), "ctf/accel_kv", csfile_path
    )
    wavelength_angstrom = energy_to_wavelength(voltage_kv)

    # extract rotations
    pose = torch.as_tensor(dataset["alignments3D/pose"], dtype=torch.float32)
    if rotation_representation == "quaternion":
        rotations = roma.rotvec_to_unitquat(pose)
    elif rotation_representation == "rotvec":
        rotations = pose

    # extract split
    split = torch.as_tensor(dataset["alignments3D/split"].astype(int))

    # extract beamtilt
    beamtiltx_rad = torch.arcsin(
        torch.as_tensor(dataset["ctf/tilt_A"][:, 0] / cs_angstrom)
    )
    beamtilty_rad = torch.arcsin(
        torch.as_tensor(dataset["ctf/tilt_A"][:, 1] / cs_angstrom)
    )

    # extract phaseshift
    phaseshift_rad = torch.as_tensor(dataset["ctf/phase_shift_rad"])

    # extract ctf shift, and add to translations
    beamshift_angstrom = torch.as_tensor(dataset["ctf/shift_A"])
    translations_angstrom -= beamshift_angstrom

    # extract trefoil. CryoSPARC's ctf/trefoil_A is a raw Å-scale
    # coefficient; specter's trefoil1/trefoil2 (see
    # aberrations._functions.trefoil) are the direct k^3-domain phase
    # coefficients in Å³, related by chi_trefoil =
    # (2*pi/3)*wavelength^2*trefoil_angstrom -- see newctf.py's
    # params_to_coeffs_odd/gen_basis_odd for the CryoSPARC-side derivation.
    trefoil_angstrom = torch.as_tensor(dataset["ctf/trefoil_A"])
    trefoil1 = (2 * torch.pi / 3) * wavelength_angstrom**2 * trefoil_angstrom[:, 0]
    trefoil2 = (2 * torch.pi / 3) * wavelength_angstrom**2 * trefoil_angstrom[:, 1]

    # extract tetrafoil. CryoSPARC's ctf/tetra_A holds 4 raw Å-scale
    # coefficients spanning secondary astigmatism (n=4, m=+-2) and true
    # tetrafoil (n=4, m=+-4); specter's tetrafoil1-4 (see
    # aberrations._functions.tetrafoil) are the direct k^4-domain phase
    # coefficients in Å⁴. See newctf.py's
    # params_to_coeffs_even/gen_basis_even for the CryoSPARC-side
    # derivation of these prefactors (including the sign/index mapping).
    tetra_angstrom = torch.as_tensor(dataset["ctf/tetra_A"])
    tetrafoil1 = -2 * torch.pi * wavelength_angstrom**3 * tetra_angstrom[:, 0]
    tetrafoil2 = 2 * torch.pi * wavelength_angstrom**3 * tetra_angstrom[:, 1]
    tetrafoil3 = (torch.pi / 2) * wavelength_angstrom**3 * tetra_angstrom[:, 2]
    tetrafoil4 = -(torch.pi / 2) * wavelength_angstrom**3 * tetra_angstrom[:, 3]

    # extract per-particle scale factors
    scale = torch.as_tensor(dataset["alignments3D/alpha"])

    # extract anisotropic magnification
    # cryosparc defines the M matrix in Fourier space, and stores it after
    # subtracting away the identity. Ghostbuster uses the real-space M instead.
    anisomag_raw = torch.as_tensor(dataset["ctf/anisomag"]).reshape(-1, 2, 2)
    anisomag: torch.Tensor | None
    if torch.allclose(torch.tensor(0.0), torch.sum(anisomag_raw)):
        anisomag = None
    else:
        anisomag = anisomag_raw + torch.eye(2).unsqueeze(0)
        # Compute the real-space equivalent matrix
        anisomag = torch.inverse(anisomag.mT)

        # correct for anisotropic shift
        corrected_shifts = translations_angstrom.unsqueeze(
            -1
        )  # Add a dimension to make it (B, 2, 1)

        # Perform batch matrix multiplication
        corrected_shifts = torch.bmm(anisomag, corrected_shifts)

        # Remove the last dimension to get (B, 2)
        corrected_shifts = corrected_shifts.squeeze(-1)
        translations_angstrom = corrected_shifts

    ctf_params = {
        "cs": cs_angstrom,
        "dfu": dfu_angstrom,
        "dfv": dfv_angstrom,
        "dfang": dfang_deg,
        "tiltx": beamtiltx_rad,
        "tilty": beamtilty_rad,
        "phaseshift": phaseshift_rad,
        "trefoil1": trefoil1,
        "trefoil2": trefoil2,
        "tetrafoil1": tetrafoil1,
        "tetrafoil2": tetrafoil2,
        "tetrafoil3": tetrafoil3,
        "tetrafoil4": tetrafoil4,
    }

    return _LoadedParameters(
        voltage_kv,
        pixel_size,
        alpha,
        rotations,
        translations_angstrom,
        ctf_params,
        scale,
        anisomag,
        split,
    )


def extract_parameters_from_csfile(
    csfile_path: str,
    halfset: Literal["A", "B", "all"] = "all",
    rotation_representation: Literal["quaternion", "rotvec"] = "quaternion",
    n_particles: int | None = None,
) -> ParticleParameters:
    """
    Extract poses and CTF parameters from CryoSPARC .cs file.

    Parameters
    ----------
    csfile_path : str
        Path of the .cs file.
    halfset : str, optional
        Which gold-standard half-set to return, from ``alignments3D/split``
        (raw values 0 and 1). Options are 'A', 'B', or 'all'. Default is 'all'.
    rotation_representation : str, optional
        Representation of rotations. 'quaternion' or 'rotvec'. Default is 'quaternion'.
    n_particles : int, optional
        If given, only the first ``n_particles`` particles (after filtering by
        ``halfset``) are returned. Default is None (return all).

    Returns
    -------
    voltage_kv : torch.Tensor
        Voltage in kV.
    pixel_size : torch.Tensor
        Pixel sizes in Å.
    alpha : torch.Tensor
        Amplitude contrast ratio.
    rotations : torch.Tensor
        Quaternions with shape (N, 4) or rotation vectors.
    translations_angstrom : torch.Tensor
        xy-translations in Å with shape (N, 2).
    ctf_params : dict[str, torch.Tensor]
        CTF parameters keyed by name: ``cs``, ``dfu``, ``dfv``, ``dfang``,
        ``tiltx``, ``tilty``, ``phaseshift``, ``trefoil1``-``2`` and
        ``tetrafoil1``-``4``, each of length N.
    scale : torch.Tensor
        Per-particle scale factors.
    anisomag : torch.Tensor or None
        Anisotropic magnification matrices (N, 2, 2) or None if identity.
    indices : torch.Tensor
        Indices of the extracted particles from the dataset.
    halfset_labels : torch.Tensor or None
        1-D integer tensor of length ``N`` with the raw ``alignments3D/split``
        values (0 or 1) -- 0 corresponds to halfset 'A', 1 to halfset 'B'.
        Only returned when ``halfset == "all"``; ``None`` otherwise.
    """
    return _extract(
        _load_csfile_parameters(csfile_path, rotation_representation),
        halfset,
        (0, 1),
        n_particles,
        "no alignments3D/split column; cannot filter by halfset.",
    )


def _blob_columns(dataset: object) -> tuple[np.ndarray, np.ndarray] | None:
    """``(blob/path, blob/idx)`` of a loaded dataset, or None if it carries no images."""
    if "blob/idx" not in dataset or "blob/path" not in dataset:  # type: ignore[operator]
        return None
    return (
        np.asarray(dataset["blob/path"]).astype(str),  # type: ignore[index]
        np.asarray(dataset["blob/idx"]).astype(np.int64),  # type: ignore[index]
    )


def _row_order(uid: np.ndarray, other_uid: np.ndarray) -> np.ndarray | None:
    """Index array reordering ``other_uid``'s rows onto ``uid``'s, or None if they differ.

    Sibling files of one particle group carry the same particles, but nothing
    guarantees the same row order, so they are matched on ``uid`` rather than
    position. Returning None on any mismatch is what keeps an unrelated ``.cs``
    sitting in the same directory from being paired in silently.
    """
    if len(uid) != len(other_uid):
        return None
    ascending = np.argsort(other_uid)
    position = np.searchsorted(other_uid[ascending], uid)
    if np.any(position >= len(ascending)):
        return None
    order = ascending[position]
    return order if np.array_equal(other_uid[order], uid) else None


def _sibling_columns(
    csfile_path: str | Path, columns: Callable[[object], tuple[np.ndarray, ...] | None]
) -> tuple[np.ndarray, ...] | None:
    """
    ``columns`` of a ``.cs`` file, or of the sibling that holds its particles.

    A job that rewrites its images keeps their blob columns in its other
    ``.cs`` output, so when ``csfile_path`` carries none, the sibling ``.cs``
    files in its directory are searched for one holding the same particles,
    matched on ``uid`` and reordered onto this file's rows.
    """
    csfile_path = Path(csfile_path)
    dataset = Dataset.load(str(csfile_path))
    found = columns(dataset)
    if found is not None:
        return found
    if "uid" not in dataset:
        return None

    uid = np.asarray(dataset["uid"])
    for sibling in sorted(csfile_path.parent.glob("*.cs")):
        if sibling.resolve() == csfile_path.resolve():
            continue
        try:
            other = Dataset.load(str(sibling))
        except Exception:  # noqa: BLE001 - an unreadable neighbour is not our problem
            continue
        found = columns(other)
        if found is None or "uid" not in other:
            continue
        order = _row_order(uid, np.asarray(other["uid"]))
        if order is None:
            continue
        logger.info("particle blob columns read from %s", sibling.name)
        return tuple(column[order] for column in found)
    return None


def particle_stack_references(
    csfile_path: str | Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Per-row ``(blob/path, blob/idx)`` for the particles a ``.cs`` file describes.

    A CryoSPARC particle image is addressed by ``blob/path`` and ``blob/idx``,
    never by its row number. A restack job writes its output stack in the order
    it read its inputs, which is not the order of the rows it emits: on a
    1000-particle restack of the CryoSPARC tutorial set, row ``i`` refers to
    slice ``(i + 370) % 1000``. Reading the stack sequentially instead pairs
    every pose with a different particle's image, and no rotationally averaged
    statistic shows it -- only a matched-index correlation does
    (:func:`specter.match.matched_index_correlation`).

    Poses and blobs routinely live in different files of the same particle
    group: a restack job puts the alignments in ``*_passthrough_particles.cs``
    and the images in ``restacked_particles.cs``. When ``csfile_path`` carries
    no blob columns of its own, sibling ``.cs`` files in the same directory are
    searched for one holding the same particles, matched on ``uid``.

    Parameters
    ----------
    csfile_path : str or Path
        Path of the ``.cs`` file.

    Returns
    -------
    tuple of numpy.ndarray, or None
        ``(paths, indices)`` in the file's own row order, where ``paths`` are
        the project-relative stack paths and ``indices`` the slice of each
        stack. None when neither this file nor any sibling carries images.
    """
    found = _sibling_columns(csfile_path, _blob_columns)
    return None if found is None else (found[0], found[1])


def _sign_column(dataset: object) -> tuple[np.ndarray] | None:
    """``blob/sign`` of a loaded dataset, or None if it does not record one."""
    if "blob/sign" not in dataset:  # type: ignore[operator]
        return None
    return (np.asarray(dataset["blob/sign"], dtype=np.float32),)  # type: ignore[index]


def particle_data_signs(csfile_path: str | Path) -> np.ndarray | None:
    """
    Per-row CryoSPARC data sign, ``blob/sign``, of a ``.cs`` file's particles.

    CryoSPARC's Data Sign says which way round a stack stores its particles:
    +1 dark on a light background, the polarity the microscope records, and
    -1 light on a dark background, the inverted polarity RELION and CryoSPARC
    extraction write. CryoSPARC multiplies each stored image by its sign
    before it displays or processes it, so ``image * sign`` is the recorded
    polarity whichever way the stack was written. Like the image addresses,
    the sign lives with the blob columns, so a passthrough file's siblings
    are searched for it (:func:`particle_stack_references`).

    Parameters
    ----------
    csfile_path : str or Path
        Path of the ``.cs`` file.

    Returns
    -------
    numpy.ndarray or None
        ``(n,)`` float32 of +1 and -1 in the file's row order, or None when
        neither the file nor a sibling records the sign.
    """
    found = _sibling_columns(csfile_path, _sign_column)
    return None if found is None else found[0]


#: The column each kind of CTF group is read from, in order of preference.
_CTF_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    # A micrograph's uid where the particles were picked in this project; the
    # per-micrograph motion file of reference-based motion correction where
    # the export carries no location (EMPIAR-13202's J130 split).
    "micrograph": (
        "location/micrograph_uid",
        "location/micrograph_path",
        "motion/path",
    ),
    "exposure_group": ("ctf/exp_group_id",),
}


def particle_ctf_groups(
    csfile_path: str | Path,
    by: Literal["micrograph", "exposure_group"],
) -> np.ndarray:
    """
    Per-row CTF group of a particle file's particles, numbered ``0 .. G-1``.

    The group is the unit one refined astigmatism and mean-defocus correction
    is shared over (`specter.ghostbuster.Reconstructor`'s ``ctf_groups``).
    ``"micrograph"`` reads ``location/micrograph_uid``, else
    ``location/micrograph_path``, else ``motion/path``, which reference-based
    motion correction writes once per micrograph. ``"exposure_group"`` reads
    ``ctf/exp_group_id``. In a RELION ``.star`` file they are ``rlnMicrographName``
    and ``rlnOpticsGroup``. Groups are numbered in order of first appearance.

    Parameters
    ----------
    csfile_path : str or Path
        Path of the ``.cs`` or ``.star`` file.
    by : {"micrograph", "exposure_group"}
        What a group is.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` int64 in the file's row order.

    Raises
    ------
    ValueError
        When the file carries none of the columns for `by`.
    """
    if by not in _CTF_GROUP_COLUMNS:
        raise ValueError(
            f"ctf_groups={by!r} must be one of {sorted(_CTF_GROUP_COLUMNS)}."
        )
    if str(csfile_path).endswith(".star"):
        from ._relion import star_group_columns

        columns, table = star_group_columns(str(csfile_path), by)
    else:
        columns, table = _CTF_GROUP_COLUMNS[by], Dataset.load(str(csfile_path))
    for column in columns:
        if column in table:
            keys = np.asarray(table[column])
            if keys.dtype.kind in "OSU":
                keys = keys.astype(str)
            _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
            # Renumber by first appearance rather than sort order.
            rank = np.empty(len(first), dtype=np.int64)
            rank[np.argsort(first)] = np.arange(len(first))
            return rank[inverse.reshape(-1)]
    raise ValueError(
        f"{Path(csfile_path).name} has none of {', '.join(columns)}; "
        f"its particles cannot be grouped by {by}."
    )


def write_poses_to_dataset(
    dataset: Dataset,
    rows: np.ndarray,
    quaternions: torch.Tensor,
    translations_angstrom: torch.Tensor,
) -> None:
    """
    Store poses in a CryoSPARC dataset, in the form the reader took them from.

    The inverse of what `extract_parameters_from_csfile` does to
    ``alignments3D/pose`` and ``alignments3D/shift``: a pose it returned,
    written here and read again, comes back unchanged. The reader subtracts
    ``ctf/shift_A`` from the shift and, where ``ctf/anisomag`` is recorded,
    applies the real-space magnification matrix to it; both are undone.

    Parameters
    ----------
    dataset : cryosparc.dataset.Dataset
        Changed in place.
    rows : numpy.ndarray
        Rows of `dataset` the poses belong to, shape (n,).
    quaternions : torch.Tensor
        Unit quaternions in roma's convention, shape (n, 4).
    translations_angstrom : torch.Tensor
        In-plane shifts in Angstrom, shape (n, 2), as the reader returns them.
    """
    shifts = translations_angstrom.detach().cpu().double().numpy()
    raw = np.asarray(dataset["ctf/anisomag"], dtype=np.float64).reshape(-1, 2, 2)
    if not np.isclose(raw.sum(), 0.0):
        # The reader applies inv((raw + 1)^T); its inverse is (raw + 1)^T.
        fourier = np.swapaxes(raw[rows] + np.eye(2), 1, 2)
        shifts = np.einsum("nij,nj->ni", fourier, shifts)
    shifts = shifts + np.asarray(dataset["ctf/shift_A"], dtype=np.float64)[rows]
    psize = np.asarray(dataset["alignments3D/psize_A"], dtype=np.float64)[rows]
    pose = roma.unitquat_to_rotvec(quaternions.detach().cpu().float()).numpy()
    dataset["alignments3D/pose"][rows] = pose
    dataset["alignments3D/shift"][rows] = shifts / psize[:, None]


def write_aberrations_to_dataset(
    dataset: Dataset,
    rows: np.ndarray,
    ctf_params: Mapping[str, np.ndarray | torch.Tensor],
    image_shift: np.ndarray,
    terms: Collection[str] = ("beam_tilt", "trefoil", "tetrafoil"),
) -> None:
    """
    Store beam tilt, trefoil, fourth-order terms and image shift in a CryoSPARC dataset.

    The inverse of what `extract_parameters_from_csfile` does to
    ``ctf/tilt_A``, ``ctf/trefoil_A`` and ``ctf/tetra_A``.

    Parameters
    ----------
    dataset : cryosparc.dataset.Dataset
        Changed in place.
    rows : numpy.ndarray
        Rows of `dataset` the values belong to, shape (n,).
    ctf_params : mapping of str to array
        ``tiltx``, ``tilty``, ``trefoil1``, ``trefoil2`` and ``tetrafoil1`` to
        ``tetrafoil4`` as the reader returns them, shape (n,) each.
    image_shift : numpy.ndarray
        Shift in Angstrom added to ``ctf/shift_A``, shape (n, 2).
    terms : collection of str, optional
        What to write; the columns of the rest are left as they are. The image
        shift goes with ``"beam_tilt"``. Default all three.
    """
    wavelength = float(
        energy_to_wavelength(float(np.asarray(dataset["ctf/accel_kv"])[0]))
    )
    cs = np.asarray(dataset["ctf/cs_mm"], dtype=np.float64)[rows] * 1e7
    p = {k: np.asarray(v, dtype=np.float64) for k, v in ctf_params.items()}
    if "beam_tilt" in terms:
        for c, name in enumerate(("tiltx", "tilty")):
            dataset["ctf/tilt_A"][rows, c] = np.sin(p[name]) * cs
        recorded = np.asarray(dataset["ctf/shift_A"], dtype=np.float64)[rows]
        dataset["ctf/shift_A"][rows] = recorded + image_shift
    third = 2 * np.pi / 3 * wavelength**2
    if "trefoil" in terms:
        for c, name in enumerate(("trefoil1", "trefoil2")):
            dataset["ctf/trefoil_A"][rows, c] = p[name] / third
    fourth = np.pi / 2 * wavelength**3
    for c, factor in enumerate((-4 * fourth, 4 * fourth, fourth, -fourth)):
        if "tetrafoil" in terms:
            dataset["ctf/tetra_A"][rows, c] = p[f"tetrafoil{c + 1}"] / factor
