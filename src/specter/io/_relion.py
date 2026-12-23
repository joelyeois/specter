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

from ._mrc import write_mrc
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


def _merge_optics(particles: pd.DataFrame, optics: pd.DataFrame) -> pd.DataFrame:
    """Merge a RELION 3.1+ ``optics`` block into the ``particles`` block."""
    particles = particles.copy()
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
        is always ``None`` (anisotropic magnification is not currently parsed
        from STAR files). ``split`` is ``None`` if the file has no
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
    if "rlnBeamTiltX" in particles.columns or "rlnBeamTiltY" in particles.columns:
        # RELION's beam tilt has the opposite sign to CryoSPARC's and
        # specter's (see `_convert`).
        ctf_params["tiltx"] = col("rlnBeamTiltX") * -1e-3
        ctf_params["tilty"] = col("rlnBeamTiltY") * -1e-3

    dropped = [
        name
        for name in ("rlnOddZernike", "rlnEvenZernike")
        if name in particles.columns
    ]
    if dropped:
        warnings.warn(
            f"{starfile_path}: {' and '.join(dropped)} (higher-order aberrations) "
            "are not read, so the transfer function is computed without them.",
            stacklevel=2,
        )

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

    # anisotropic magnification is not currently parsed from STAR files
    anisomag: torch.Tensor | None = None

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
) -> None:
    """
    Save particle stack as MRCS and create RELION .star file.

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
        ``dfang`` (degrees) and ``phaseshift`` (radians). Missing keys are
        written as zero, and a missing ``dfv`` as ``dfu``.
    dose_per_angstrom : torch.Tensor or float, optional
        Total electron dose (fluence) per particle image in e⁻/Å². Saved as
        ``specterDosePerAngstrom``.
    coincidence_radius : torch.Tensor or float, optional
        Coincidence radius per particle in pixels. Saved as ``specterCoincidenceRadius``.
    bfactor : torch.Tensor or float, optional
        Per-particle B-factor. Saved as ``specterBfactor``.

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
    d = {
        "rlnVoltage": _scalar_col(voltage, n),
        # Å -> mm before broadcasting, not after, so this goes through the
        # same helper as every other scalar column rather than being the one
        # exception to it. `cs_angstrom` always comes from `ctf_params` and is a
        # tensor, so the division is safe ahead of the None check.
        "rlnSphericalAberration": _scalar_col(cs_angstrom / 1e7, n),
        "rlnAmplitudeContrast": _scalar_col(alpha, n),
        "rlnImagePixelSize": _scalar_col(dx, n),
        "rlnImageName": [str(i) + "@" + filename + ".mrcs" for i in range(1, n + 1)],
        "rlnDefocusU": dfu,
        "rlnDefocusV": dfv,
        "rlnDefocusAngle": dfang,
        # RELION reads the phase shift in degrees; specter carries radians.
        "rlnPhaseShift": torch.as_tensor(pshift) * 180 / torch.pi,
        "rlnOriginXAngst": translations[:, 0],
        "rlnOriginYAngst": translations[:, 1],
    }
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
    starfile.write(particles_df, star_path, overwrite=True)
    _console.print(f"  [green]✓[/green] {star_path}")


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

    df = pd.DataFrame(data=d)

    star_path = os.path.join(output_dir, filename + ".star")
    starfile.write(df, star_path, overwrite=True)
    _console.print(f"  [green]✓[/green] {star_path}")
    return star_path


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
