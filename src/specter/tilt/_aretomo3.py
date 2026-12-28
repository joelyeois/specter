"""
Parsers for AreTomo3's [2]_ tilt-geometry output formats (``.aln``,
global-shift CSV, ``.xf``) into quaternions and shifts for
:class:`~specter.imaging.Poses`. AreTomo3 runs AreTomo's tomographic
alignment [1]_; the ``.xf`` file and the tilt-axis angle convention are
IMOD's [3]_.

References
----------
.. [1] Zheng, S., Wolff, G., Greenan, G., Chen, Z., Faas, F. G. A., Bárcena, M.,
   Koster, A. J., Cheng, Y., & Agard, D. A. (2022). AreTomo: An integrated
   software package for automated marker-free, motion-corrected
   cryo-electron tomographic alignment and reconstruction. *Journal of
   Structural Biology: X*, 6, 100068. https://doi.org/10.1016/j.yjsbx.2022.100068
.. [2] Peck, A., Yu, Y., Paraan, M., Kimanius, D., Ermel, U. H., Hutchings, J.,
   et al. (2026). AreTomoLive: automated reconstruction of comprehensively
   corrected and denoised cryo-electron tomograms in real time and at high
   throughput. *Nature Methods*, 23(6), 1121–1125.
   https://doi.org/10.1038/s41592-026-03093-y (describes AreTomo3; source:
   https://github.com/czimaginginstitute/AreTomo3)
.. [3] Kremer, J. R., Mastronarde, D. N., & McIntosh, J. R. (1996). Computer
   visualization of three-dimensional image data using IMOD. *Journal of
   Structural Biology*, 116(1), 71–76. https://doi.org/10.1006/jsbi.1996.0013
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import roma
import torch

from ..options import EwaldSphereSign


def tilt_to_quaternions(
    tilt_angles_deg: torch.Tensor | Sequence[float],
    rot_deg: float,
) -> torch.Tensor:
    """
    Convert AreTomo3 tilt angles and tilt-axis angle to rotation quaternions.

    AreTomo3 parameterises the tilt geometry with a per-series tilt-axis
    angle (the ``ROT`` column in the ``.aln`` file) and per-tilt tilt angles
    (the ``TILT`` column).  This function converts that representation to
    unit quaternions suitable for :class:`~specter.imaging.Poses`.

    Using quaternions (rather than ``Poses.tilt_series(angles)``) is
    necessary when the tilt axis is not exactly horizontal (``'x'``) or
    vertical (``'y'``), which is typical for real data.

    Parameters
    ----------
    tilt_angles_deg : sequence of float or torch.Tensor, shape (N,)
        Per-tilt tilt angles in degrees (``TILT`` column from the ``.aln``
        file or ``tilt_angles`` key from :func:`read_aretomo3_aln`).
    rot_deg : float
        Tilt-axis angle in degrees (``ROT`` column of the ``.aln`` file,
        constant across a series), measured counter-clockwise from the image
        y axis as in IMOD: AreTomo3 rotates each image by ``ROT`` to bring
        the tilt axis onto y before reconstructing. 0° is SPECTER's ``'y'``
        axis, 90° its ``-x``.

    Returns
    -------
    quaternions : torch.Tensor, shape (N, 4)
        Unit quaternions in ``[x, y, z, w]`` order, one per tilt.  Pass
        directly as the ``quaternions`` of :class:`~specter.imaging.Poses`.

    Notes
    -----
    The tilt angle enters with its own sign about that axis. Verified
    against AreTomo3 2.2.2 itself: a bead phantom projected by SPECTER's
    tilt-series forward model with these quaternions and reconstructed by
    AreTomo3 (``-Cmd 2``) from the same ``.aln`` returns the beads at their
    positions in SPECTER's frame, without a mirror.

    Examples
    --------
    >>> shifts = read_aretomo3_global_shifts("TS_001_AT_GL.csv")
    >>> quats = tilt_to_quaternions(shifts["tilt_angles"], shifts["tilt_axis"][0].item())
    """
    theta = torch.deg2rad(torch.as_tensor(tilt_angles_deg, dtype=torch.float32))  # (N,)
    phi = torch.deg2rad(torch.tensor(rot_deg, dtype=torch.float32))  # scalar

    # Unit tilt axis in the image plane: ROT counter-clockwise from +y.
    axis = torch.stack([-phi.sin(), phi.cos(), torch.tensor(0.0)], dim=0)  # (3,)

    rotvecs = theta.unsqueeze(-1) * axis.unsqueeze(0)  # (N, 3)
    return roma.rotvec_to_unitquat(rotvecs)  # (N, 4)


def read_aretomo3_aln(
    aln_path: str,
    pixel_size: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Read per-tilt alignment parameters from an AreTomo3 ``.aln`` file.

    Parameters
    ----------
    aln_path : str
        Path to the ``*.aln`` file produced by AreTomo3.
    pixel_size : float
        Pixel size in Å used to convert shifts from pixels to Å.

    Returns
    -------
    quaternions : torch.Tensor, shape (N_tilts, 4)
        Per-tilt rotation quaternions ``[x, y, z, w]`` encoding the tilt
        angle and tilt-axis direction (``ROT`` column).  Pass directly as
        the ``quaternions`` of :class:`~specter.imaging.Poses`.
    translations : torch.Tensor, shape (N_tilts, 2)
        Per-tilt XY translations in Å, ordered ``[tx, ty]``.  Pass
        directly as the ``shifts`` of :class:`~specter.imaging.Poses`.

    Notes
    -----
    Shifts are stored in the ``.aln`` file in full-resolution pixels.
    AreTomo3 aligns a raw image by sampling it at ``R(ROT) u + (TX, TY)``
    (``GCorrPatchShift``), so the raw image holds its content displaced by
    ``+(TX, TY)``. SPECTER displaces content by ``-t``, so the
    translations are ``-(TX, TY) * pixel_size``. The tilt-axis angle
    (``ROT`` column, constant per series) is used to build the quaternions
    via :func:`tilt_to_quaternions`.

    Examples
    --------
    >>> quats, translations = read_aretomo3_aln("TS_001.aln", pixel_size=1.35)
    >>> poses = Poses(quats, translations, ids=torch.arange(len(quats)))
    >>> series = Sample.from_volume(volume, 1.35).tilt_series(
    ...     poses, exposure, voltage=300.0, micrograph_size=512
    ... )
    """
    global_rows: list[list[float]] = []

    with open(aln_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "Local Alignment" in line:
                    break
                continue
            global_rows.append([float(v) for v in line.split()])

    if not global_rows:
        raise ValueError(f"No global alignment data found in {aln_path}")

    data = np.array(global_rows, dtype=np.float32)

    tilt_axis = data[0, 1]
    shift_pixels = torch.tensor(data[:, 3:5], dtype=torch.float32)
    tilt_angles = torch.tensor(data[:, 9], dtype=torch.float32)

    translations = -shift_pixels * pixel_size
    quaternions = tilt_to_quaternions(tilt_angles, float(tilt_axis))

    return quaternions, translations


def read_aretomo3_global_shifts(
    csv_path: str,
    pixel_size: float | None = None,
) -> dict[str, torch.Tensor]:
    """
    Read per-tilt alignment shifts from an AreTomo3 global alignment CSV.

    Parses the ``*_AT_GL.csv`` file written by AreTomo3 into
    ``<outdir>/<prefix>_Log/``.  Returns the shifts as a ``translations``
    tensor in Å, in the convention of :class:`~specter.imaging.Poses`.

    Parameters
    ----------
    csv_path : str
        Path to the ``*_AT_GL.csv`` file.
    pixel_size : float, optional
        Pixel size in Å.  When ``None`` (default), the value embedded in
        column 4 of the CSV is used.  Pass an explicit value to override it.

    Returns
    -------
    dict with keys:

    ``translations`` : torch.Tensor, shape (N_tilts, 2)
        Per-tilt XY translations in Å, ordered ``[tx, ty]``, ready for
        direct use as the ``shifts`` of :class:`~specter.imaging.Poses`.
    ``tilt_angles`` : torch.Tensor, shape (N_tilts,)
        Tilt angles in degrees (in the order written by AreTomo3,
        typically acquisition order).
    ``tilt_axis`` : torch.Tensor, shape (N_tilts,)
        Per-tilt tilt-axis angles in degrees.
    ``shift_pixels`` : torch.Tensor, shape (N_tilts, 2)
        Raw shifts ``[sx, sy]`` in full-resolution pixels before the
        Å conversion.

    Notes
    -----
    **Units**: AreTomo3 stores all shifts in full-resolution pixels.
    The binning factor used internally during XCF measurement is
    immediately reversed in ``CProjAlignMain::mMeasure`` before the
    shifts are stored in ``CAlignParam``, so no binning correction is
    needed here.

    **Sign convention**: the shifts are the ones AreTomo3 *corrects* with,
    ``g(u) = f(u + s)``, so the raw image holds its content displaced by
    ``+s``. SPECTER displaces content by ``-t``, so
    reproducing the raw image takes the opposite sign (see
    :func:`read_aretomo3_aln`, which was checked against AreTomo3 itself):

    .. code-block:: text

        tx = -shift_x × pixel_size
        ty = -shift_y × pixel_size

    **CSV column layout** (written by ``CAreTomoMain::mLogGlobalShift``)::

        col 0 : tilt index (0-based)
        col 1 : acquisition index
        col 2 : tilt angle (degrees)
        col 3 : pixel size (Å/pixel)
        col 4 : cumulative dose (e⁻/Å²)
        col 5 : tilt-axis angle (degrees)
        col 6 : shift_x (full-resolution pixels)
        col 7 : shift_y (full-resolution pixels)

    Examples
    --------
    >>> result = read_aretomo3_global_shifts("TS_001_AT_GL.csv")
    >>> poses = Poses.tilt_series(
    ...     result["tilt_angles"], shifts=result["translations"]
    ... )
    """
    data = np.loadtxt(csv_path, comments="#")
    if data.ndim == 1:
        data = data[np.newaxis, :]

    tilt_angles = torch.tensor(data[:, 2], dtype=torch.float32)
    csv_pixel_size = float(data[0, 3])
    tilt_axis = torch.tensor(data[:, 5], dtype=torch.float32)
    shift_pixels = torch.tensor(data[:, 6:8], dtype=torch.float32)

    ps = pixel_size if pixel_size is not None else csv_pixel_size
    translations = -shift_pixels * ps

    return {
        "translations": translations,
        "tilt_angles": tilt_angles,
        "tilt_axis": tilt_axis,
        "shift_pixels": shift_pixels,
    }


def read_aretomo3_xf(
    xf_path: str,
    pixel_size: float,
) -> dict[str, torch.Tensor]:
    """
    Read per-tilt alignment shifts from an AreTomo3 IMOD ``.xf`` file.

    The ``.xf`` format stores a 2-D affine transform per tilt that
    combines tilt-axis de-rotation with the image-plane shift.  This
    function inverts the rotation to recover the raw image-plane shifts
    and returns them in the convention of :class:`~specter.imaging.Poses`.

    Parameters
    ----------
    xf_path : str
        Path to the ``*_st.xf`` file produced by AreTomo3.
    pixel_size : float
        Pixel size in Å, used to convert shifts from pixels to Å.

    Returns
    -------
    dict with keys:

    ``translations`` : torch.Tensor, shape (N_tilts, 2)
        Per-tilt XY translations in Å, ordered ``[tx, ty]``, ready for
        direct use as the ``shifts`` of :class:`~specter.imaging.Poses`.
    ``shift_pixels`` : torch.Tensor, shape (N_tilts, 2)
        Raw image-plane shifts ``[sx, sy]`` in full-resolution pixels,
        recovered by undoing the tilt-axis rotation embedded in the
        ``.xf`` entries.
    ``rotation_matrices`` : torch.Tensor, shape (N_tilts, 2, 2)
        The 2×2 rotation matrices extracted from the ``.xf`` file,
        one per tilt.

    Notes
    -----
    **IMOD .xf format** — each line is::

        a11  a12  a21  a22  dx  dy

    where ``[[a11, a12], [a21, a22]] = R(−tilt_axis)`` and the encoded
    shifts ``[dx, dy]`` are::

        [dx, dy] = R(−tilt_axis) @ [−sx, −sy]

    Inverting gives the raw image-plane shifts::

        [sx, sy] = −Rᵀ(−tilt_axis) @ [dx, dy]
                 = −[[a11, a21], [a12, a22]] @ [dx, dy]

    **Sign convention** and **units**: same as
    :func:`read_aretomo3_global_shifts`.  Prefer that function when the
    ``*_AT_GL.csv`` is available — it provides shifts directly without
    needing to invert the rotation.

    **Dark frames**: AreTomo3 writes identity-matrix lines (``1 0 0 1 0 0``)
    for dark (excluded) tilts in the ``.xf`` file.  The resulting
    ``translations`` for those rows will be ``[0, 0]``, which is
    harmless but the tilt ordering follows the raw MRC stack, not
    acquisition order.
    """
    data = np.loadtxt(xf_path, comments="#")
    if data.ndim == 1:
        data = data[np.newaxis, :]

    a11, a12, a21, a22 = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    dx, dy = data[:, 4], data[:, 5]

    # Recover raw image-plane shift: [sx, sy] = -R^T @ [dx, dy]
    sx = -(a11 * dx + a21 * dy)
    sy = -(a12 * dx + a22 * dy)

    shift_pixels = torch.tensor(np.stack([sx, sy], axis=-1), dtype=torch.float32)
    translations = -shift_pixels * pixel_size

    rotation_matrices = torch.tensor(
        np.stack([a11, a12, a21, a22], axis=-1).reshape(-1, 2, 2),
        dtype=torch.float32,
    )

    return {
        "translations": translations,
        "shift_pixels": shift_pixels,
        "rotation_matrices": rotation_matrices,
    }


def write_tilt_geometry(
    stem: str,
    tilt_angles_deg: torch.Tensor | Sequence[float],
    rot_deg: float,
    image_size: int,
    ctf_params: dict[str, torch.Tensor],
    defocus_hand: EwaldSphereSign,
) -> list[str]:
    """
    Write the geometry of an unshifted tilt series in AreTomo3's and IMOD's formats.

    ``{stem}.aln``, ``{stem}_CTF.txt`` and ``{stem}_TLT.txt`` are AreTomo3's
    alignment, CTF and acquisition-order files, and ``{stem}.xf`` and
    ``{stem}.tlt`` IMOD's transforms and tilt angles. Each has one row per
    image, in the order of the stack, which is the order of acquisition.

    Parameters
    ----------
    stem : str
        Output path without an extension.
    tilt_angles_deg : sequence of float or torch.Tensor, shape (N,)
        Tilt angles in degrees, in the order of the stack.
    rot_deg : float
        Tilt-axis angle in degrees, counter-clockwise from the image y axis
        (:func:`tilt_to_quaternions`).
    image_size : int
        Width of the square images in pixels.
    ctf_params : dict of torch.Tensor
        ``dfu`` (Å) and optionally ``dfv`` (Å), ``dfang`` (degrees) and
        ``phaseshift`` (radians), each of shape ``(N,)``.
    defocus_hand : {"negative", "positive"}
        The Ewald-sphere sign the images were formed with, written as
        ``dfHand`` (:func:`aretomo3_defocus_hand`).

    Returns
    -------
    list of str
        The paths written.
    """
    angles = [float(a) for a in tilt_angles_deg]
    n = len(angles)
    dfu = ctf_params["dfu"]
    dfv = ctf_params.get("dfv", dfu)
    zeros = torch.zeros(n)
    dfang = ctf_params.get("dfang", zeros)
    phase = ctf_params.get("phaseshift", zeros)
    df_hand = -1 if defocus_hand == "positive" else 1

    aln = (
        "# AreTomo Alignment / Priims bprmMn\n"
        f"# RawSize = {image_size} {image_size} {n}\n"
        "# NumPatches = 0\n"
        "# AlphaOffset =     0.00\n"
        "# BetaOffset =     0.00\n"
        "# SEC     ROT         GMAG       TX          TY      "
        "SMEAN     SFIT    SCALE     BASE     TILT\n"
    ) + "".join(
        f"{i:5d} {rot_deg:10.4f}  1.00000 {0.0:10.3f} {0.0:10.3f}  "
        f"1.00  1.00  1.00  0.00 {a:10.4f}\n"
        for i, a in enumerate(angles)
    )
    ctf = (
        "# Columns: #1 micrograph number; #2 - defocus 1 [A]; #3 - defocus 2; "
        "#4 - azimuth of astigmatism; #5 - additional phase shift [radian]; "
        "#6 - cross correlation; #7 - spacing (in Angstroms) up to which CTF "
        "rings were fit successfully; #8 - dfHand\n"
    ) + "".join(
        f"{i + 1:4d} {float(dfu[i]):10.2f} {float(dfv[i]):10.2f} "
        f"{float(dfang[i]):8.2f} {float(phase[i]):10.4f} {1.0:9.4f} "
        f"{10.0:9.4f} {df_hand:4d}\n"
        for i in range(n)
    )
    # R(-ROT): IMOD turns each image to bring the tilt axis onto y.
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    xf = f"{c:12.7f}{s:12.7f}{0.0 - s:12.7f}{c:12.7f}{0.0:12.3f}{0.0:12.3f}\n" * n
    tlt = "".join(f"{a:10.4f}\n" for a in angles)

    order = "".join(f"{a:10.4f} {i + 1:4d}\n" for i, a in enumerate(angles))

    paths = []
    for suffix, text in (
        (".aln", aln),
        ("_CTF.txt", ctf),
        (".xf", xf),
        (".tlt", tlt),
        ("_TLT.txt", order),
    ):
        with open(stem + suffix, "w") as fh:
            fh.write(text)
        paths.append(stem + suffix)
    return paths


def aretomo3_defocus_hand(df_hand: int) -> EwaldSphereSign:
    """
    The Ewald-sphere sign that AreTomo3's defocus handedness corresponds to.

    AreTomo3 records, as ``dfHand`` in its CTF file, which way the defocus
    changes across a tilted specimen. SPECTER's forward model expresses the
    same choice as the sign of the Ewald-sphere curvature
    (``Propagation.ews_curvature_sign``, `TomogramGhostbuster`'s
    ``defocus_hand``), which decides whether a point at height ``z`` in a
    tilt's beam frame is imaged at defocus ``df - z`` (``"positive"``) or
    ``df + z`` (``"negative"``).

    Parameters
    ----------
    df_hand : int
        ``dfHand``, +1 or -1.

    Returns
    -------
    {"negative", "positive"}
        ``"positive"`` for -1 and ``"negative"`` for +1, for poses read by
        :func:`read_aretomo3_aln`.

    Notes
    -----
    The mapping of -1 was measured: on a tilt series whose CTF file records
    ``dfHand = -1``, with poses from :func:`read_aretomo3_aln`, half-dose
    cross-validation preferred ``"positive"``, and ``"negative"`` scored
    below a model with one defocus per image. The mapping of +1 is its
    mirror and has not been measured on a dataset.
    """
    if df_hand not in (1, -1):
        raise ValueError(f"dfHand={df_hand!r}; expected +1 or -1")
    return "positive" if df_hand == -1 else "negative"


def read_aretomo3_ctf(
    ctf_path: str,
) -> tuple[dict[str, torch.Tensor], EwaldSphereSign | None]:
    """
    Read per-tilt CTF parameters and the defocus hand from an AreTomo3 CTF file.

    Parameters
    ----------
    ctf_path : str
        Path to the ``*_CTF.txt`` file AreTomo3 writes, in CTFFIND's column
        layout with the handedness appended.

    Returns
    -------
    ctf_params : dict of torch.Tensor
        ``dfu`` and ``dfv`` (the larger and smaller defocus, Å), ``dfang``
        (the astigmatism azimuth, degrees) and ``phaseshift`` (radians), each
        of shape ``(N_tilts,)`` in the file's row order, as the
        reconstructors' ``ctf_params`` take them. The spherical aberration
        is not in the file; add ``cs`` (Å) before use.
    defocus_hand : {"negative", "positive"} or None
        `TomogramGhostbuster`'s ``defocus_hand`` for poses read by
        :func:`read_aretomo3_aln` (:func:`aretomo3_defocus_hand`), or
        ``None`` when the file has no ``dfHand`` column.

    Notes
    -----
    Columns: 1 micrograph number, 2 and 3 defocus (Å), 4 azimuth of
    astigmatism (degrees), 5 additional phase shift (radians), 6 cross
    correlation, 7 the spacing (Å) to which the fit held, 8 ``dfHand``.
    """
    data = np.loadtxt(ctf_path, comments="#", ndmin=2)
    if data.shape[1] < 5:
        raise ValueError(f"{ctf_path} has {data.shape[1]} columns; expected at least 5")
    ctf_params = {
        "dfu": torch.tensor(data[:, 1], dtype=torch.float32),
        "dfv": torch.tensor(data[:, 2], dtype=torch.float32),
        "dfang": torch.tensor(data[:, 3], dtype=torch.float32),
        "phaseshift": torch.tensor(data[:, 4], dtype=torch.float32),
    }
    if data.shape[1] < 8:
        return ctf_params, None
    hands = {int(round(v)) for v in data[:, 7]}
    if len(hands) != 1:
        raise ValueError(f"{ctf_path} records more than one dfHand: {sorted(hands)}")
    return ctf_params, aretomo3_defocus_hand(hands.pop())
