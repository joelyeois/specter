"""
RELION ``.star`` input and output: reads a refinement's parameters and
writes particle and micrograph star files for simulated data.
"""

from __future__ import annotations

import os
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import roma
import starfile
import torch
from rich.console import Console

from ..constants import energy_to_wavelength
from ..options import EwaldSphereSign
from ._mrc import write_mrc
from ._zernike import (
    EVEN,
    ODD,
    apply_even,
    apply_odd,
    even_from_tetrafoil,
    odd_from_trefoil,
    read_zernike,
    zernike_text,
)
from ._common import (
    ParticleParameters,
    _extract,
    _LoadedParameters,
    _uniform_scalar,
)

_console = Console()

_REQUIRED_STAR_COLUMNS = (
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnImagePixelSize",
    "rlnDefocusU",
)


#: What RELION reads from the optics block alone (`ObservationModel`'s
#: constructor). It ignores these in the particles block without a word.
OPTICS_ONLY = (
    "rlnBeamTiltX",
    "rlnBeamTiltY",
    "rlnOddZernike",
    "rlnEvenZernike",
    "rlnMagMat00",
    "rlnMagMat01",
    "rlnMagMat10",
    "rlnMagMat11",
)


#: The columns each kind of CTF group is read from, in order of preference.
#: specter's own keeps an optics group together once its half-sets have been
#: refined to values, and so to RELION optics groups, of their own.
STAR_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "micrograph": ("rlnMicrographName",),
    "exposure_group": ("specterExposureGroup", "rlnOpticsGroup"),
}


def star_group_columns(star_path: str, by: str) -> tuple[tuple[str, ...], pd.DataFrame]:
    """The columns that can say `by`, and the particles table to look for them in."""
    data = starfile.read(star_path)
    table = data["particles"] if isinstance(data, dict) else data
    return STAR_GROUP_COLUMNS[by], table


def _merge_optics(particles: pd.DataFrame, optics: pd.DataFrame) -> pd.DataFrame:
    """Merge a RELION 3.1+ ``optics`` block into the ``particles`` block."""
    particles = particles.copy()
    ignored = [c for c in OPTICS_ONLY if c in particles.columns]
    if ignored:
        warnings.warn(
            f"{', '.join(ignored)} in the particles block are ignored, as RELION "
            "ignores them: from version 3.1 it reads them from the optics block.",
            stacklevel=4,
        )
        particles = particles.drop(columns=ignored)
    if "rlnOpticsGroup" in particles.columns and "rlnOpticsGroup" in optics.columns:
        shared = [
            c
            for c in optics.columns
            if c in particles.columns and c != "rlnOpticsGroup"
        ]
        return particles.merge(
            optics.drop(columns=shared), on="rlnOpticsGroup", how="left"
        )
    if len(optics) > 1:
        raise ValueError(
            "STAR file has multiple optics groups but the particles table has "
            "no 'rlnOpticsGroup' column to match them against."
        )
    for col in optics.columns:
        if col not in particles.columns:
            particles[col] = optics[col].iloc[0]
    return particles


def _load_starfile_parameters(
    starfile_path: str,
    rotation_representation: Literal["quaternion", "rotvec"],
) -> _LoadedParameters:
    """Load and derive all per-particle imaging parameters from a RELION STAR file, unfiltered.

    Returns
    -------
    tuple
        ``(voltage_kv, pixel_size, alpha, rotations, translations_angstrom, ctf_params,
        scale, anisomag, split)`` for every particle in the file. ``anisomag``
        is ``None`` without a magnification matrix, and ``split`` without a
        ``rlnRandomSubset`` column.
    """
    data = starfile.read(starfile_path)
    if isinstance(data, dict):
        if "particles" not in data or "optics" not in data:
            raise KeyError(
                "Multi-block STAR file must contain 'optics' and 'particles' blocks."
            )
        particles = _merge_optics(data["particles"], data["optics"])
    else:
        particles = data

    missing = [c for c in _REQUIRED_STAR_COLUMNS if c not in particles.columns]
    if missing:
        raise KeyError(f"STAR file is missing required column(s): {', '.join(missing)}")

    n = len(particles)

    def col(name: str, default: float = 0.0) -> torch.Tensor:
        if name in particles.columns:
            return torch.as_tensor(
                particles[name].to_numpy(dtype=np.float64), dtype=torch.float32
            )
        return torch.full((n,), float(default))

    voltage_kv = _uniform_scalar(col("rlnVoltage"), "rlnVoltage", starfile_path)
    pixel_size = _uniform_scalar(
        col("rlnImagePixelSize"), "rlnImagePixelSize", starfile_path
    )
    alpha = _uniform_scalar(
        col("rlnAmplitudeContrast"), "rlnAmplitudeContrast", starfile_path
    )

    cs_angstrom = col("rlnSphericalAberration") * 1e7
    dfu_angstrom = col("rlnDefocusU")
    dfv_angstrom = (
        col("rlnDefocusV") if "rlnDefocusV" in particles.columns else dfu_angstrom
    )
    dfang_deg = col("rlnDefocusAngle")
    # RELION stores phase shift in degrees, unlike specter's internal radians
    phaseshift_rad = col("rlnPhaseShift") * torch.pi / 180

    ctf_params = {
        "cs": cs_angstrom,
        "dfu": dfu_angstrom,
        "dfv": dfv_angstrom,
        "dfang": dfang_deg,
        "phaseshift": phaseshift_rad,
    }
    # RELION's beam tilt has the opposite sign to CryoSPARC's and specter's
    # (see `_convert`).
    ctf_params["tiltx"] = col("rlnBeamTiltX") * -1e-3
    ctf_params["tilty"] = col("rlnBeamTiltY") * -1e-3
    for name in ("trefoil1", "trefoil2", *(f"tetrafoil{i}" for i in range(1, 5))):
        ctf_params[name] = torch.zeros(n)
    zernike_shift = _add_zernike(ctf_params, particles, voltage_kv, starfile_path)

    # extract rotations (RELION ZYZ Euler convention: rot, tilt, psi)
    if {"rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"} <= set(particles.columns):
        euler_deg = torch.stack(
            [col("rlnAngleRot"), col("rlnAngleTilt"), col("rlnAnglePsi")], dim=-1
        )
        if rotation_representation == "quaternion":
            rotations = roma.euler_to_unitquat("ZYZ", euler_deg, degrees=True)
        else:
            rotations = roma.euler_to_rotvec("ZYZ", euler_deg, degrees=True)
    else:
        rotations = (
            torch.tensor([[0.0, 0.0, 0.0, 1.0]] * n)
            if rotation_representation == "quaternion"
            else torch.zeros(n, 3)
        )

    # extract translations
    if {"rlnOriginXAngst", "rlnOriginYAngst"} <= set(particles.columns):
        translations_angstrom = torch.stack(
            [col("rlnOriginXAngst"), col("rlnOriginYAngst")], dim=-1
        )
    elif {"rlnOriginX", "rlnOriginY"} <= set(particles.columns):
        translations_px = torch.stack([col("rlnOriginX"), col("rlnOriginY")], dim=-1)
        translations_angstrom = translations_px * pixel_size
    else:
        translations_angstrom = torch.zeros(n, 2)

    # extract per-particle CTF scale factor
    scale = col("rlnCtfScalefactor", default=1.0)

    # RELION's matrix acts on frequencies. specter's is its real-space
    # counterpart, which carries the shift to the corrected image as well.
    anisomag = _star_magnification(particles)
    if anisomag is not None:
        translations_angstrom = (anisomag @ translations_angstrom[..., None])[..., 0]
    if zernike_shift is not None:
        translations_angstrom = translations_angstrom + zernike_shift

    # extract half-set label (raw RELION values: 1 or 2)
    split = (
        col("rlnRandomSubset").to(torch.int64)
        if "rlnRandomSubset" in particles.columns
        else None
    )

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


def _add_zernike(
    ctf_params: dict[str, torch.Tensor],
    particles: pd.DataFrame,
    voltage_kv: torch.Tensor,
    source: str,
) -> torch.Tensor | None:
    """
    Add the file's Zernike coefficients to `ctf_params`, in place.

    Returns the image shift, in Å, that the odd ones contain; None without any.
    """
    names = [n for n in ("rlnEvenZernike", "rlnOddZernike") if n in particles.columns]
    if not names:
        return None
    wavelength = float(energy_to_wavelength(float(voltage_kv)))
    ctf = {k: v.double().numpy() for k, v in ctf_params.items()}
    shift = None
    if "rlnEvenZernike" in names:
        even = read_zernike(
            particles["rlnEvenZernike"], len(EVEN), "rlnEvenZernike", source
        )
        apply_even(ctf, even, wavelength)
    if "rlnOddZernike" in names:
        odd = read_zernike(
            particles["rlnOddZernike"], len(ODD), "rlnOddZernike", source
        )
        shift = torch.as_tensor(apply_odd(ctf, odd, wavelength), dtype=torch.float32)
    for name, value in ctf.items():
        ctf_params[name] = torch.as_tensor(value, dtype=torch.float32)
    return shift


def _star_magnification(particles: pd.DataFrame) -> torch.Tensor | None:
    """specter's real-space magnification matrices, or None when all are identity."""
    names = ("rlnMagMat00", "rlnMagMat01", "rlnMagMat10", "rlnMagMat11")
    if not any(name in particles.columns for name in names):
        return None
    identity = (1.0, 0.0, 0.0, 1.0)
    matrix = np.stack(
        [
            particles[name].to_numpy(dtype=np.float64)
            if name in particles.columns
            else np.full(len(particles), value)
            for name, value in zip(names, identity, strict=True)
        ],
        axis=1,
    )
    if np.allclose(matrix, identity, atol=1e-8):
        return None
    fourier = torch.as_tensor(matrix, dtype=torch.float32).reshape(-1, 2, 2)
    return torch.inverse(fourier.mT)


def extract_parameters_from_starfile(
    starfile_path: str,
    halfset: Literal["A", "B", "all"] = "all",
    rotation_representation: Literal["quaternion", "rotvec"] = "quaternion",
    n_particles: int | None = None,
) -> ParticleParameters:
    """
    Extract poses and CTF parameters from a RELION-format STAR file.

    Equivalent to :func:`~specter.io.extract_parameters_from_csfile`, but for
    RELION ``.star`` files instead of CryoSPARC ``.cs`` files. Supports both
    the single-block layout written by :func:`create_particle_starfile` and
    the two-block (``optics`` + ``particles``) layout used by RELION 3.1+.

    Parameters
    ----------
    starfile_path : str
        Path of the .star file.
    halfset : str, optional
        Which gold-standard half-set to return, from ``rlnRandomSubset``
        (raw values 1 and 2). Options are 'A', 'B', or 'all'. Default is 'all'.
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
        Pixel size in Å.
    alpha : torch.Tensor
        Amplitude contrast ratio.
    rotations : torch.Tensor
        Quaternions with shape (N, 4) or rotation vectors.
    translations_angstrom : torch.Tensor
        xy-translations in Å with shape (N, 2).
    ctf_params : dict[str, torch.Tensor]
        CTF parameters keyed by name (``cs``, ``dfu``, ``dfv``, ``dfang``,
        ``phaseshift``, plus ``tiltx``/``tilty`` if present in the file).
    scale : torch.Tensor
        Per-particle CTF scale factor (``rlnCtfScalefactor``), or ones if absent.
    anisomag : None
        Always ``None`` — anisotropic magnification is not currently parsed
        from STAR files.
    indices : torch.Tensor
        Indices of the extracted particles from the file.
    halfset_labels : torch.Tensor or None
        1-D integer tensor of length ``N`` with the raw ``rlnRandomSubset``
        values (1 or 2) -- 1 corresponds to halfset 'A', 2 to halfset 'B'.
        Only returned when ``halfset == "all"``; ``None`` otherwise.
    """
    return _extract(
        _load_starfile_parameters(starfile_path, rotation_representation),
        halfset,
        (1, 2),
        n_particles,
        ("STAR file has no 'rlnRandomSubset' column; cannot filter by halfset."),
    )


def _check_per_particle_lengths(
    n: int,
    per_particle: dict[str, object],
    broadcast: dict[str, object],
) -> None:
    """
    Fail before anything is written if a column's length does not fit `n` images.

    ``per_particle`` arguments (poses, shifts, the CTF table) carry one entry
    per particle and must be exactly `n` long. A sequence of some other length
    means the caller's images and its metadata describe different particle
    sets, and pairing them by position would silently mislabel every row:
    image `i` written with particle `j`'s defocus and pose.

    ``broadcast`` arguments are per-file constants that :func:`_scalar_col`
    expands, so length 1 is as valid a spelling as a bare float.

    This is not hypothetical. A multi-GPU ``specter simulate particles``
    driven from a ``cs_path`` reassembled only rank 0's share of the images
    while keeping the metadata for the whole set, and the mismatch surfaced
    as a ``RuntimeError`` from ``Tensor.expand`` inside a CTF column --
    after the ``.mrcs`` had already been written, leaving a half-length
    stack on disk with no STAR file beside it. The check therefore runs
    before the first write, so a rejected call leaves nothing behind.
    """
    bad: dict[str, int] = {}

    def note(name: str, value: object, allow_scalar_length: bool) -> None:
        length = _length_or_none(value)
        if length is None or length == n:
            return
        if allow_scalar_length and length == 1:
            return
        bad[name] = length

    for name, value in per_particle.items():
        if isinstance(value, dict):
            for key, entry in value.items():
                note(f"{name}[{key!r}]", entry, allow_scalar_length=False)
        elif value is not None:
            note(name, value, allow_scalar_length=False)
    for name, value in broadcast.items():
        if value is not None:
            note(name, value, allow_scalar_length=True)

    if bad:
        detail = ", ".join(f"{k} has {v}" for k, v in sorted(bad.items()))
        raise ValueError(
            f"per-particle metadata does not match the {n} image(s) given: {detail}. "
            "Pass metadata for exactly the particles being written -- a positional "
            "pairing of different-length sequences would give every image the wrong "
            "pose and CTF."
        )


def _length_or_none(value: object) -> int | None:
    """Length of a per-particle sequence, or None for a scalar/unsized value."""
    shape = getattr(value, "shape", None)
    if shape is not None:
        return int(shape[0]) if len(shape) else None
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return None


def _scalar_col(
    value: "torch.Tensor | np.ndarray | float | int | None", n: int
) -> torch.Tensor | None:
    """
    Broadcast a per-file constant to one float column of length `n`.

    Every scalar a caller hands a STAR writer goes through here, for two
    reasons that only show up in the written file.

    A 0-dim tensor written through unconverted reaches `starfile` as an
    object and lands as its repr -- ``tensor(300.)`` instead of
    ``300.000000`` -- giving a file RELION and CryoSPARC cannot read, in the
    columns that drive the CTF. That is exactly what
    :func:`extract_parameters_from_csfile` returns for voltage, pixel size
    and alpha, so feeding its output straight back into a writer was the
    easy way to hit it.

    And the column's dtype should not depend on the incidental type of the
    argument: ``voltage=300`` would otherwise write an integer column and
    ``voltage=300.0`` a float one. float32 is enough for what is written --
    `starfile` emits six decimals, which round-trips a pixel size like
    1.0621 exactly.

    A value already of length `n` passes through; any other length raises,
    which is the intended behaviour for something documented as a constant.

    ``None`` is returned unchanged rather than raising, since these arguments
    are optional and a caller may legitimately have nothing to record. It
    still writes an empty column, which this function deliberately does not
    change.
    """
    if value is None:
        return None
    return torch.as_tensor(value, dtype=torch.float32).expand(n)


def create_particle_starfile(
    particles: torch.Tensor,
    rotations: torch.Tensor | np.ndarray | None = None,
    translations: torch.Tensor | np.ndarray | None = None,
    alpha: float = 0.1,
    output_dir: str = "",
    voltage: float | None = None,
    dx: float | None = None,
    filename: str = "particles",
    ctf_params: dict[str, torch.Tensor] | None = None,
    dose_per_angstrom: torch.Tensor | float | None = None,
    coincidence_radius: torch.Tensor | float | None = None,
    bfactor: torch.Tensor | float | None = None,
    anisomag: torch.Tensor | None = None,
    micrographs: np.ndarray | torch.Tensor | None = None,
    halfset: np.ndarray | torch.Tensor | None = None,
    classes: torch.Tensor | np.ndarray | None = None,
) -> None:
    """
    Save particle stack as MRCS and create RELION .star file.

    The file has RELION 3.1's two blocks. Voltage, spherical aberration, beam
    tilt, trefoil, tetrafoil and the magnification matrix are written to
    ``optics``, the only place RELION reads the last four from; particles that
    differ in any of them get optics groups of their own.

    Parameters
    ----------
    particles : torch.Tensor or np.ndarray
        Stack of 2D particle images, shape (N, H, W).
    rotations : torch.Tensor or np.ndarray, optional
        Pose information per particle. Can be quaternions (N,4), matrices (N,3,3),
        or rotation vectors (N,3). Default is None.
    translations : torch.Tensor or np.ndarray, optional
        Translations per particle (x, y) in Å. Default is None.
    alpha : float, optional
        Amplitude contrast ratio. Default is 0.1.
    output_dir : str, optional
        Directory to save MRCS and STAR files. Default is "" (current directory).
    voltage : float, optional
        Electron beam accelerating voltage in kV. Required.
    dx : float, optional
        Pixel size in Å. Required.
    filename : str, optional
        Name of the output starfile and mrcfile (without extension). Default is "particles".
    ctf_params : dict[str, torch.Tensor], optional
        CTF parameters for each particle, keyed by name as
        :attr:`specter.imaging.CTF.params` is: ``cs``, ``dfu``, ``dfv`` (Å),
        ``dfang`` (degrees), ``phaseshift``, ``tiltx``, ``tilty`` (radians),
        ``trefoil1``, ``trefoil2`` (rad Å^3) and ``tetrafoil1`` to
        ``tetrafoil4`` (rad Å^4). Missing keys are written as zero, and a
        missing ``dfv`` as ``dfu``.
    dose_per_angstrom : torch.Tensor or float, optional
        Total electron dose (fluence) per particle image in e⁻/Å². Saved as
        ``specterDosePerAngstrom``.
    coincidence_radius : torch.Tensor or float, optional
        Coincidence radius per particle in pixels. Saved as ``specterCoincidenceRadius``.
    bfactor : torch.Tensor or float, optional
        Per-particle B-factor. Saved as ``specterBfactor``.
    anisomag : torch.Tensor, optional
        Magnification matrices as specter images with them, shape (N, 2, 2).
    micrographs : array, optional
        Which micrograph each particle is from, as integers counted from 0,
        shape (N,). Saved as ``rlnMicrographName``. Default None leaves the
        column out.
    halfset : array, optional
        The half-set of each particle, 1 or 2 as RELION numbers them, shape
        (N,). Saved as ``rlnRandomSubset``. Default None leaves it out.
    classes : array, optional
        Which structure each particle is of, counted from 1, shape (N,). Saved
        as ``rlnClassNumber``. Default None leaves it out.

    Notes
    -----
    ``dose_per_angstrom``, ``coincidence_radius`` and ``bfactor`` are only
    recorded in the STAR file if explicitly passed here — they are not
    inferred from anywhere else. Pass them from the objects
    the stack was simulated with (``poses.quaternions``, ``poses.shifts``,
    ``ctf.params``, ``exposure.dose``), so the STAR file cannot drift from
    what was simulated.
    """

    if ctf_params is not None and not isinstance(ctf_params, dict):
        raise TypeError(
            "ctf_params must be a dict keyed by parameter name "
            f"(e.g. CTF.params), not {type(ctf_params).__name__}"
        )

    # Before the .mrcs is written, so a mismatch cannot leave a stack on
    # disk that no STAR file describes.
    n = len(particles)
    _check_per_particle_lengths(
        n,
        per_particle={
            "rotations": rotations,
            "translations": translations,
            "ctf_params": ctf_params,
            "anisomag": anisomag,
            "micrographs": micrographs,
            "halfset": halfset,
            "classes": classes,
        },
        broadcast={
            "voltage": voltage,
            "dx": dx,
            "alpha": alpha,
            "dose_per_angstrom": dose_per_angstrom,
            "coincidence_radius": coincidence_radius,
            "bfactor": bfactor,
        },
    )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # create projections mrcs file
    mrcs_path = os.path.join(output_dir, filename + ".mrcs")
    write_mrc(mrcs_path, particles, dx)

    _console.print(f"  [green]✓[/green] {mrcs_path}")

    # convert rotations to Relion euler
    euler = None
    if rotations is not None:
        rotations_t = torch.as_tensor(rotations, dtype=torch.float32)
        if len(rotations_t.shape) == 3:
            # N x 3 x 3 -> rotation matrices (re-orthonormalized, matching
            # scipy's from_matrix Markley-SVD correction for inexact input)
            R = roma.special_procrustes(rotations_t)
        elif rotations_t.shape[-1] == 4:
            # N x 4 -> quaternions
            R = roma.unitquat_to_rotmat(rotations_t)
        elif rotations_t.shape[-1] == 3:
            # N x 3 -> rotvec
            R = roma.rotvec_to_rotmat(rotations_t)
        euler = roma.rotmat_to_euler("ZYZ", R, degrees=True).numpy()

    # create associated starfile
    translations = (
        torch.zeros(n, 2) if translations is None else torch.as_tensor(translations)
    )

    # None means "all zeros"
    zeros = torch.zeros(n)
    ctf_params = ctf_params or {}
    cs_angstrom = ctf_params.get("cs", zeros)
    dfu = ctf_params.get("dfu", zeros)
    dfv = ctf_params.get("dfv", dfu)
    dfang = ctf_params.get("dfang", zeros)
    pshift = ctf_params.get("phaseshift", zeros)

    # Broadcast to length n rather than written through as-is. A 0-dim tensor
    # reaches `starfile` as an object and is written as its repr --
    # `tensor(300.)` in place of `300.000000` -- producing a file RELION and
    # CryoSPARC cannot read, in the three columns that drive the CTF. That is
    # exactly what `extract_parameters_from_csfile` hands back for voltage,
    # pixel size and alpha, so the round trip through this function was the
    # easy way to hit it.
    optics_columns = {
        "rlnVoltage": _scalar_col(voltage, n),
        # Å -> mm before broadcasting, not after, so this goes through the
        # same helper as every other scalar column rather than being the one
        # exception to it. `cs_angstrom` always comes from `ctf_params` and is a
        # tensor, so the division is safe ahead of the None check.
        "rlnSphericalAberration": _scalar_col(cs_angstrom / 1e7, n),
        "rlnAmplitudeContrast": _scalar_col(alpha, n),
        "rlnImagePixelSize": _scalar_col(dx, n),
        "rlnImageSize": np.full(n, particles.shape[-1]),
        "rlnImageDimensionality": np.full(n, 2),
        **_aberration_columns(ctf_params, n),
    }
    if anisomag is not None:
        real = torch.as_tensor(anisomag, dtype=torch.float64)
        fourier = torch.inverse(real).mT
        for c, name in enumerate(("00", "01", "10", "11")):
            optics_columns[f"rlnMagMat{name}"] = fourier.reshape(n, 4)[:, c].numpy()
        # The file's origins are those of the image as recorded.
        translations = (fourier.mT @ translations.double()[..., None])[..., 0]
    optics, groups = group_optics(pd.DataFrame(optics_columns))
    d = {
        "rlnImageName": [str(i) + "@" + filename + ".mrcs" for i in range(1, n + 1)],
        "rlnOpticsGroup": groups,
        "rlnDefocusU": dfu,
        "rlnDefocusV": dfv,
        "rlnDefocusAngle": dfang,
        # RELION reads the phase shift in degrees; specter carries radians.
        "rlnPhaseShift": torch.as_tensor(pshift) * 180 / torch.pi,
        "rlnOriginXAngst": translations[:, 0],
        "rlnOriginYAngst": translations[:, 1],
    }
    if micrographs is not None:
        d["rlnMicrographName"] = [
            f"{filename}_micrograph_{int(i) + 1:06d}.mrc" for i in micrographs
        ]
    if halfset is not None:
        d["rlnRandomSubset"] = np.asarray(halfset).astype(int)
    if classes is not None:
        d["rlnClassNumber"] = np.asarray(classes).astype(int)
    if euler is not None:
        d["rlnAngleRot"] = euler[:, 0]
        d["rlnAngleTilt"] = euler[:, 1]
        d["rlnAnglePsi"] = euler[:, 2]

    if dose_per_angstrom is not None:
        d["specterDosePerAngstrom"] = _scalar_col(dose_per_angstrom, n)
    if coincidence_radius is not None:
        d["specterCoincidenceRadius"] = _scalar_col(coincidence_radius, n)
    if bfactor is not None:
        d["specterBfactor"] = _scalar_col(bfactor, n)

    particles_df = pd.DataFrame(data=d)

    star_path = os.path.join(output_dir, filename + ".star")
    starfile.write(
        {"optics": optics, "particles": particles_df}, star_path, overwrite=True
    )
    _console.print(f"  [green]✓[/green] {star_path}")


def _aberration_columns(
    ctf_params: dict[str, torch.Tensor], n: int
) -> dict[str, np.ndarray | list[str]]:
    """The optics columns of beam tilt, trefoil and tetrafoil; none when all are zero."""

    def term(name: str) -> np.ndarray:
        value = torch.as_tensor(ctf_params.get(name, 0.0)).detach().cpu().double()
        return value.reshape(-1).expand(n).numpy()

    columns: dict[str, np.ndarray | list[str]] = {}
    tilt = [term("tiltx"), term("tilty")]
    if np.any(tilt):
        for axis, value in zip("XY", tilt, strict=True):
            columns[f"rlnBeamTilt{axis}"] = -1e3 * value
    trefoil = term("trefoil1"), term("trefoil2")
    if np.any(trefoil):
        columns["rlnOddZernike"] = zernike_text(odd_from_trefoil(*trefoil))
    tetrafoil = np.stack([term(f"tetrafoil{i}") for i in range(1, 5)], axis=1)
    if np.any(tetrafoil):
        columns["rlnEvenZernike"] = zernike_text(even_from_tetrafoil(tetrafoil))
    return columns


def group_optics(per_particle: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Collapse per-particle optics to unique rows, numbered from 1.

    Parameters
    ----------
    per_particle : pandas.DataFrame
        The optics values of each particle.

    Returns
    -------
    optics : pandas.DataFrame
        One row per distinct set, in order of first appearance.
    groups : numpy.ndarray
        The ``rlnOpticsGroup`` each particle belongs to.
    """
    groups = per_particle.groupby(list(per_particle.columns), sort=False).ngroup()
    optics = per_particle.drop_duplicates().reset_index(drop=True)
    numbers = np.arange(1, len(optics) + 1)
    optics.insert(0, "rlnOpticsGroup", numbers)
    optics.insert(1, "rlnOpticsGroupName", [f"opticsGroup{i}" for i in numbers])
    return optics, groups.to_numpy() + 1


def create_micrograph_starfile(
    n: int,
    voltage: float,
    pixel_size: float,
    alpha: float,
    ctf_params: dict,
    output_dir: str = "",
    filename: str = "micrographs",
    dose_per_angstrom: torch.Tensor | float | None = None,
    coincidence_radius: torch.Tensor | float | None = None,
    bfactor: torch.Tensor | float | None = None,
    tilt_angles: torch.Tensor | None = None,
    tilt_axis: Literal["x", "y"] | None = None,
    pre_exposure: torch.Tensor | None = None,
) -> str:
    """
    Create a RELION-compatible .star file for a simulated micrograph stack.

    Parameters
    ----------
    n : int
        Number of micrographs.
    voltage : float
        Electron beam accelerating voltage in kV.
    pixel_size : float
        Pixel size in Å.
    alpha : float
        Amplitude contrast ratio.
    ctf_params : dict
        CTF parameters, each a 1-D tensor of length n. Expected keys:
        ``cs`` (Å), ``dfu`` (Å), and optionally ``dfv`` (Å), ``dfang`` (deg).
    output_dir : str, optional
        Directory to save the STAR file. Default is "" (current directory).
    filename : str, optional
        Base name for the output files (no extension). Default is "micrographs".
    dose_per_angstrom : torch.Tensor or float, optional
        Total electron dose (fluence) per micrograph in e⁻/Å². Saved as
        ``specterDosePerAngstrom``.
    coincidence_radius : torch.Tensor or float, optional
        Coincidence radius per micrograph in pixels. Saved as ``specterCoincidenceRadius``.
    bfactor : torch.Tensor or float, optional
        B-factor per micrograph. Saved as ``specterBfactor``.
    tilt_angles : torch.Tensor, optional
        Tilt angles in degrees for each micrograph. Saved as ``specterTiltAngle``.
    tilt_axis : {"x", "y"}, optional
        The axis `tilt_angles` turn the specimen about. When given, the file is
        also a RELION 5 tilt-series table: it gains the ``rlnTomo*`` columns,
        and its block is named after the series (:func:`tomogram_name`). A
        tilt about x is written as ``rlnTomoXTilt``, so that RELION's
        tomogram has the axes of the specimen volume.
    pre_exposure : torch.Tensor, optional
        Dose in e⁻/Å² received before each image. Saved as
        ``rlnMicrographPreExposure``, which RELION requires of a tilt series.

    Returns
    -------
    star_path : str
        Path to the saved STAR file.
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    zeros = torch.zeros(n)
    cs_angstrom = ctf_params.get("cs", zeros)
    dfu = ctf_params.get("dfu", zeros)
    dfv = ctf_params.get("dfv", dfu)
    dfang = ctf_params.get("dfang", zeros)

    d = {
        "rlnMicrographName": [str(i + 1) + "@" + filename + ".mrcs" for i in range(n)],
        # Broadcast, not written through -- see create_particle_starfile for
        # what a 0-dim tensor does to these columns.
        "rlnVoltage": _scalar_col(voltage, n),
        # Å -> mm before broadcasting, not after, so this goes through the
        # same helper as every other scalar column rather than being the one
        # exception to it. `cs_angstrom` always comes from `ctf_params` and is a
        # tensor, so the division is safe ahead of the None check.
        "rlnSphericalAberration": _scalar_col(cs_angstrom / 1e7, n),
        "rlnAmplitudeContrast": _scalar_col(alpha, n),
        "rlnImagePixelSize": _scalar_col(pixel_size, n),
        "rlnDefocusU": dfu,
        "rlnDefocusV": dfv,
        "rlnDefocusAngle": dfang,
    }
    if "phaseshift" in ctf_params:
        # RELION's column is in degrees, as csparc2star writes CryoSPARC's
        # ctf/phase_shift_rad; specter holds radians.
        d["rlnPhaseShift"] = _scalar_col(
            torch.rad2deg(
                torch.as_tensor(ctf_params["phaseshift"], dtype=torch.float64)
            ),
            n,
        )

    if dose_per_angstrom is not None:
        d["specterDosePerAngstrom"] = _scalar_col(dose_per_angstrom, n)
    if coincidence_radius is not None:
        d["specterCoincidenceRadius"] = _scalar_col(coincidence_radius, n)
    if bfactor is not None:
        d["specterBfactor"] = _scalar_col(bfactor, n)
    if tilt_angles is not None:
        d["specterTiltAngle"] = torch.as_tensor(tilt_angles)
    if pre_exposure is not None:
        d["rlnMicrographPreExposure"] = torch.as_tensor(pre_exposure)
    if tilt_axis is not None:
        if tilt_angles is None:
            raise ValueError("tilt_axis needs tilt_angles")
        angles = torch.as_tensor(tilt_angles)
        about_x = tilt_axis == "x"
        d["rlnTomoNominalStageTiltAngle"] = angles
        # RELION turns the specimen the other way: with these signs its
        # tomogram is the specimen volume, and without them its z mirror image.
        d["rlnTomoXTilt"] = 0.0 - angles if about_x else zeros
        d["rlnTomoYTilt"] = zeros if about_x else 0.0 - angles
        d["rlnTomoZRot"] = zeros
        d["rlnTomoXShiftAngst"] = zeros
        d["rlnTomoYShiftAngst"] = zeros

    df = pd.DataFrame(data=d)

    star_path = os.path.join(output_dir, filename + ".star")
    table = df if tilt_axis is None else {tomogram_name(filename): df}
    starfile.write(table, star_path, overwrite=True)
    _console.print(f"  [green]✓[/green] {star_path}")
    return star_path


def tomogram_name(filename: str) -> str:
    """The RELION name of the series saved as `filename`: it without whitespace."""
    return "_".join(filename.split())


def create_tomogram_starfile(
    filename: str,
    volume_shape: tuple[int, int, int],
    pixel_size: float,
    voltage: float,
    cs: float,
    alpha: float,
    defocus_hand: EwaldSphereSign,
    output_dir: str = "",
) -> str:
    """
    Create the RELION 5 tomogram set that names one simulated tilt series.

    Written as ``{filename}_tomograms.star``. It points at
    ``{filename}.star``, written by :func:`create_micrograph_starfile` with a
    ``tilt_axis``; paths in both are relative to `output_dir`.

    Parameters
    ----------
    filename : str
        Base name of the tilt series' files.
    volume_shape : tuple of int
        ``(nz, ny, nx)`` of the specimen volume, whose voxels RELION's
        unbinned coordinates then count.
    pixel_size : float
        Pixel size in Å.
    voltage : float
        Accelerating voltage in kV.
    cs : float
        Spherical aberration in mm.
    alpha : float
        Amplitude contrast ratio.
    defocus_hand : {"negative", "positive"}
        The Ewald-sphere sign the images were formed with, written as
        ``rlnTomoHand``: +1 for ``"negative"``, where a point nearer the
        volume's last slice has the larger defocus, and -1 for ``"positive"``.
    output_dir : str, optional
        Directory to save the file. Default is "" (current directory).

    Returns
    -------
    str
        Path to the saved file.
    """
    nz, ny, nx = volume_shape
    row = {
        "rlnTomoName": [tomogram_name(filename)],
        "rlnTomoTiltSeriesStarFile": [filename + ".star"],
        "rlnVoltage": [float(voltage)],
        "rlnSphericalAberration": [float(cs)],
        "rlnAmplitudeContrast": [float(alpha)],
        "rlnMicrographOriginalPixelSize": [float(pixel_size)],
        "rlnTomoTiltSeriesPixelSize": [float(pixel_size)],
        "rlnTomoHand": [1.0 if defocus_hand == "negative" else -1.0],
        "rlnOpticsGroupName": ["opticsGroup1"],
        "rlnTomoSizeX": [nx],
        "rlnTomoSizeY": [ny],
        "rlnTomoSizeZ": [nz],
    }
    path = os.path.join(output_dir, filename + "_tomograms.star")
    starfile.write({"global": pd.DataFrame(row)}, path, overwrite=True)
    _console.print(f"  [green]✓[/green] {path}")
    return path


def read_micrograph_starfile(starfile_path: str) -> dict[str, torch.Tensor]:
    """
    Read the CTF terms of a micrograph or tilt-series STAR file.

    The inverse of :func:`create_micrograph_starfile` for the transfer
    function, in the ``ctf_params`` convention: ``cs``, ``dfu`` and ``dfv`` in
    Å, ``dfang`` in degrees and ``phaseshift`` in radians, converted from
    RELION's ``rlnPhaseShift`` in degrees. ``phaseshift`` is present only
    when the file has that column.

    Parameters
    ----------
    starfile_path : str
        A STAR file with one row per micrograph or tilt.

    Returns
    -------
    dict of str to torch.Tensor
        One value per row for each term.
    """
    df = starfile.read(starfile_path)
    if isinstance(df, dict):
        df = next(iter(df.values()))

    def col(name: str) -> torch.Tensor:
        return torch.as_tensor(df[name].to_numpy(), dtype=torch.float32)

    params = {
        "cs": col("rlnSphericalAberration") * 1e7,
        "dfu": col("rlnDefocusU"),
        "dfv": col("rlnDefocusV") if "rlnDefocusV" in df else col("rlnDefocusU"),
        "dfang": col("rlnDefocusAngle")
        if "rlnDefocusAngle" in df
        else torch.zeros(len(df)),
    }
    if "rlnPhaseShift" in df:
        params["phaseshift"] = torch.deg2rad(col("rlnPhaseShift"))
    return params
