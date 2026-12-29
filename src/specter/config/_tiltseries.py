"""TiltSeriesConfig: parameters for cryoET tilt-series generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from ._common_fields import (
    klim_setting,
    alpha_setting,
    bfactor_setting,
    bulk_scattering_factors_setting,
    cc_setting,
    convergence_angle_setting,
    cs_setting,
    deltaI_I_setting,
    deltaV_V_setting,
    detector_model_setting,
    dose_envelope_setting,
    energy_spread_setting,
    ice_cache_dir_setting,
    noise_model_setting,
    oversample_setting,
    save_exitwaves_setting,
    scattering_model_setting,
    temporal_coherence_setting,
    voltage_setting,
    absorption_model_setting,
    dose_envelope_target_setting,
    ice_motion_variance_setting,
    inelastic_mfp_solvent_setting,
    inelastic_mfp_specimen_setting,
    job_id_setting,
    objective_aperture_setting,
    phase_plate_cuton_setting,
    phase_plate_setting,
    aberration_backend_setting,
    lpp_dual_laser_setting,
    lpp_setting,
    phase_shift_rad_setting,
    output_dir_setting,
    project_setting,
    seed_setting,
)
from ._field import help_of, setting
from ._scalar_range import ScalarOrRange
from typing import Literal
from specter.options import (
    AbsorptionModel,
    PhasePlate,
    DeformationModel,
    DetectorModel,
    DoseEnvelopeTarget,
    IceModel,
    Interpolation,
    NoiseModel,
    ScatteringFactors,
    TiltAxis,
    TiltScheme,
    TemporalCoherence,
)


@dataclass
class TiltSeriesConfig:
    """Parameters for cryoET tilt-series generation, loaded from a TOML config file.

    Loads a pre-built specimen volume and simulates the tilted acquisition
    (multislice scattering, CTF, dose, detector, noise) -- this is the
    imaging half of the cryo-ET pipeline only. For the specimen-building
    half, see `specter build tomogram` (`TomogramConfig`/
    `specter.specimen.tomogram.TomogramSpecimenGenerator`), which writes a
    `.mrc` volume that `volume_path` below then loads directly.
    """

    # --- Specimen source ---
    # Path to a pre-built (Z, Y, X) scattering-potential volume (.mrc/.mrcs/.pt),
    # e.g. `specter build tomogram`'s own output. Required.
    volume_path: str = setting(
        "",
        help=(
            "Path to a pre-built (Z, Y, X) scattering-potential volume "
            "(.mrc/.mrcs/.pt), already in scattering-potential units, such as "
            "the output of `specter build tomogram`. Required unless "
            "--tomogram_config builds the volume in the same command."
        ),
    )

    # --- Microscope / physics ---
    # Å/voxel of the loaded volume -- must match whatever produced it (e.g.
    # `TomogramConfig.voxel_size`), not auto-detected from the file itself.
    voxel_size: float = setting(
        5.0,
        help=(
            "Voxel size of the loaded volume, in Angstrom. It must "
            "match whatever produced it."
        ),
        check="positive",
    )
    micrograph_size: int | None = setting(
        None,
        help=(
            "Output tilt-image size in pixels (square). Defaults "
            "to the XY dimension of the specimen volume, or to the field "
            "of view of a tomogram built with max_tilt_angle."
        ),
        check="positive",
    )
    voltage: float = voltage_setting()  # kV
    dose_per_tilt: float = setting(
        3.0,
        help="Total dose for each tilt image in e-/Angstrom^2.",
        check="non_negative",
    )  # e⁻/Å², per tilt angle
    n_frames: int = setting(
        10,
        help=(
            "Number of movie frames per tilt. Only affects the image "
            "when coincidence_radius > 0, which is what splits the dose into "
            "frames; ignored otherwise."
        ),
        check="positive",
    )  # movie frames per tilt
    cs: float = cs_setting()  # mm
    alpha: float = alpha_setting()  # unitless, amplitude contrast ratio
    phase_shift_rad: float = phase_shift_rad_setting()  # radians
    phase_plate: PhasePlate = phase_plate_setting()
    phase_plate_cuton: float | None = phase_plate_cuton_setting()  # 1/A
    aberration_backend: Literal["legacy", "torch_ctf"] = aberration_backend_setting()
    lpp_NA: float | None = lpp_setting("NA")
    lpp_laser_wavelength_angstrom: float | None = lpp_setting(
        "laser_wavelength_angstrom"
    )
    lpp_focal_length_angstrom: float | None = lpp_setting("focal_length_angstrom")
    lpp_laser_xy_angle_deg: float | None = lpp_setting("laser_xy_angle_deg")
    lpp_laser_xz_angle_deg: float | None = lpp_setting("laser_xz_angle_deg")
    lpp_laser_long_offset_angstrom: float | None = lpp_setting(
        "laser_long_offset_angstrom"
    )
    lpp_laser_trans_offset_angstrom: float | None = lpp_setting(
        "laser_trans_offset_angstrom"
    )
    lpp_laser_polarization_angle_deg: float | None = lpp_setting(
        "laser_polarization_angle_deg"
    )
    lpp_peak_phase_deg: float | None = lpp_setting("peak_phase_deg")
    lpp_dual_laser: bool = lpp_dual_laser_setting()
    absorption_model: AbsorptionModel = absorption_model_setting()
    inelastic_mfp_solvent: float | None = inelastic_mfp_solvent_setting()  # Å
    inelastic_mfp_specimen: float | None = inelastic_mfp_specimen_setting()  # Å
    objective_aperture: float | None = objective_aperture_setting()  # mrad

    # --- Envelopes ---
    convergence_angle: float | None = convergence_angle_setting()  # mrad
    cc: float | None = cc_setting()  # mm
    energy_spread: float = energy_spread_setting()  # eV (FWHM)
    deltaV_V: float = deltaV_V_setting()  # unitless (ΔV/V)
    deltaI_I: float = deltaI_I_setting()  # unitless (ΔI/I)
    temporal_coherence: TemporalCoherence = temporal_coherence_setting()
    dose_envelope: bool = dose_envelope_setting()
    dose_envelope_target: DoseEnvelopeTarget = dose_envelope_target_setting(
        "specimen",
        "Each tilt is damaged by its own dose after the pre-exposure of the tilts before it.",
    )

    # --- Defocus ---
    defocus: float = setting(
        22000.0,
        help="Defocus in Angstrom (positive = underfocus).",
        check="non_negative_ordered",
    )  # Å (positive = underfocus)

    # --- Tilt geometry ---
    min_tilt_angle: float = setting(
        -45.0, help="Minimum tilt angle in degrees."
    )  # degrees
    max_tilt_angle: float = setting(
        45.0, help="Maximum tilt angle in degrees."
    )  # degrees
    n_tilts: int = setting(
        61,
        help="Number of tilt angles (evenly spaced from min to max).",
        check="positive",
    )
    tilt_scheme: TiltScheme = setting(
        "sequential",
        help=(
            "Order the evenly spaced tilts are recorded in: 'sequential' (one sweep "
            "from min to max) or 'dose_symmetric' (from the tilt nearest zero "
            "outwards, alternating sides, positive first). The stack is written in "
            "this order, and each tilt's pre-exposure is the dose of those before it."
        ),
    )
    tilt_angles: str | list[float] | None = setting(
        None,
        help=(
            "Every tilt angle in degrees, in acquisition order, separated by commas "
            "(a list in a TOML config), e.g. 0,3,-3,-6,6. For grouped, bidirectional, "
            "off-zero or uneven series; replaces min_tilt_angle, max_tilt_angle, "
            "n_tilts and tilt_scheme."
        ),
    )  # degrees
    tilt_axis: TiltAxis = setting("y", help="Tilt axis.")

    # --- Specimen deformation ---
    # settings.Deformation, spelled with a `deformation_` prefix. Off by
    # default: a rigid specimen, as every series before it.
    deformation_model: DeformationModel = setting(
        "none",
        help=(
            "Beam-induced bending of the specimen over the series: 'dome' (a film "
            "over a circular support hole, clamped at its rim), 'random' (a smooth "
            "random deflection with no support geometry, for a cell or a lamella), "
            "or 'none'. Every point moves with the bent midplane as in a thin plate, "
            "and each tilt sees the bend grown to the exposure it was recorded at."
        ),
    )
    deformation_height: float | None = setting(
        None,
        help=(
            "Scale of the bend once the burst is over, in Angstrom: the dome's "
            "central deflection (positive towards the volume's last z slice) or "
            "the random deflection's RMS. Required with a model. Measured: "
            "150-250 A over holey carbon (Brilot et al. 2012), below 1 A on gold "
            "foil with narrow holes (Naydenova et al. 2020)."
        ),
    )  # Å
    deformation_hole_radius: float = setting(
        6000.0,
        help="deformation_model='dome' only: support hole radius in Angstrom.",
        check="positive",
    )  # Å
    deformation_hole_offset: ScalarOrRange = setting(
        0.0,
        help=(
            "deformation_model='dome' only: the hole's centre relative to the "
            "volume's centre as 'x,y' in Angstrom ([x, y] in TOML). A tilt series "
            "images a patch of a hole, so this decides whether it sees the "
            "dome's crown, its flank or its rim."
        ),
    )  # Å, [x, y]
    deformation_correlation_length: float = setting(
        10000.0,
        help=(
            "deformation_model='random' only: length over which the deflection "
            "decorrelates, in Angstrom. Default 1 um, within the 0.33-2.9 um "
            "fitted to beam-induced motion (Zivanov et al. 2019)."
        ),
        check="positive",
    )  # Å
    deformation_burst_dose: float = setting(
        2.0,
        help=(
            "Exposure in e-/Angstrom^2 over which the bend develops: the "
            "deflection at accumulated exposure D is height * (1 - exp(-D / "
            "burst_dose))."
        ),
        check="positive",
    )  # e⁻/Å²
    deformation_labels: str | None = setting(
        None,
        help=(
            "Instance-label volume (.mrc) on the specimen volume's grid, 0 for "
            "background. Each labelled object no wider than 1000 Angstrom is "
            "displaced and turned by the bend as a rigid body rather than "
            "strained with the film around it. Default: the `_protein_labels.mrc` "
            "that `specter build tomogram` writes beside the volume, when it is "
            "there; without one the whole specimen follows the film."
        ),
    )
    deformation_picks_dir: str | None = setting(
        None,
        help=(
            "Directory of copick .ndjson picks for the specimen, e.g. `specter "
            "build tomogram`'s output directory. Each pick file is written again "
            "per tilt with the positions and orientations the bend gave its "
            "particles at that tilt."
        ),
    )

    # --- Models ---
    scattering_model: Literal["multislice", "firstborn", "projection", "ctf"] = (
        scattering_model_setting()
    )
    noise_model: NoiseModel = noise_model_setting()
    coincidence_radius: float = setting(
        0.0,
        help=(
            "Effective coincidence exclusion radius in pixels "
            "(exclusion area = pi*r^2) for direct-detector modelling."
        ),
        check="non_negative_ordered",
    )  # pixels; 0 = plain Poisson
    ice_model: IceModel = setting(
        "gd",
        help=(
            "Ice generation algorithm: 'gd' (IceBank cache), 'random' "
            "(cheap RandomIcemaker), or 'none'."
        ),
    )
    ice_cache_dir: str | None = (
        ice_cache_dir_setting()
    )  # defaults to the bundled ice_data/ice_cache
    ice_relax_steps: int = setting(
        0,
        help=(
            "Local MLBOP relaxation steps used to heal ice tile "
            "seams (ice_model='gd' only)."
        ),
        check="non_negative",
    )  # local MLBOP seam-relaxation steps for ice_model="gd"
    ice_motion_variance: float | None = ice_motion_variance_setting(
        "Each tilt's ice is filtered at that tilt's own dose."
    )
    # Everything specter renders that is NOT a biomolecule: the ice.
    # Kept separate from `scattering_factors` on purpose -- Shtyrov fits bonded
    # species of biomolecules over 0.011-0.62 1/A, so bulk materials are out of
    # its domain and a mean inner potential (a k=0 quantity) extrapolates below
    # the fitted range. Kirkland/Lobato/Peng are per-element, valid at k=0, and
    # agree there. See ice._kernels.build_water_kernel for the measurements.
    bulk_scattering_factors: ScatteringFactors = bulk_scattering_factors_setting()
    # Fraction of Nyquist, not 1/A: Scattering masks k <= klim * k_nyquist.
    # Kirkland recommends 0.66 (2/3) to prevent multislice FFT aliasing, but
    # that costs real spatial resolution, so the default keeps the full range
    # and accepts the aliasing. Exposed so a caller can make the other choice.
    klim: float | None = klim_setting()  # fraction of Nyquist
    oversample: int = oversample_setting()
    interpolation: Interpolation = setting(
        "cubic",
        help=(
            "How each tilt reads the volume between its voxels: cubic (a cubic "
            "B-spline) | linear (trilinear). Trilinear takes about 0.6 of the "
            "time per tilt and attenuates fine detail: at a period of 2.5 "
            "voxels it keeps 0.5 of the power, where the spline keeps 0.9."
        ),
    )
    bfactor: float | None = bfactor_setting()  # A^2
    pad_fft: bool = setting(
        True,
        help=(
            "Give the multislice canvas a zero-filled margin so the FFT cannot "
            "join the frame's opposite edges. Under tilt those edges cross the "
            "slab at different depths, and without the margin the image's edges "
            "darken: a uniform slab at 60 degrees is 16% off flat. Costs about "
            "5-9% per tilt."
        ),
    )
    detector_model: DetectorModel = detector_model_setting()
    detector_pixel_size: float | None = setting(
        None,
        help=(
            "Pixel size in Angstrom at which the frames were recorded, when the "
            "volume's voxel is not that pixel (a binned simulation). The detector MTF "
            "is evaluated on this physical pixel. Unset: the voxel is the pixel."
        ),
        check="positive",
    )  # Å

    # --- Post-processing ---
    normalize_tilt_series: bool = setting(
        False, help="Normalize each tilt image to zero mean and unit std."
    )
    save_exitwaves: bool = save_exitwaves_setting()

    # --- Compute ---
    device: str = setting(
        "cuda",
        help=(
            "Device to use: cpu | cuda | cuda:0 | 0,1,2,3. A comma-separated "
            "list of GPUs shares the tilts among them, one worker process "
            "each; the series is the one a single device makes."
        ),
    )  # falls back to CPU when none is available

    # --- Reproducibility ---
    seed: int | None = seed_setting(
        "ice and noise sampling, and for the tomogram --tomogram_config builds "
        "when that config sets no seed of its own"
    )

    # --- Output ---
    # One path field, not one per layout: this is the single directory a run
    # writes under, read as the leaf when untracked and as the root of the
    # numbered job tree when tracked. `None` rather than a baked-in default
    # because which default applies is not knowable until tracking is -- see
    # pipelines._common.resolve_output_dir.
    output_dir: str | None = output_dir_setting("save output files", "tiltseries")
    filename: str = setting(
        "tilt_series", help="Base name for output files (no extension)."
    )

    # --- Job tracking (opt-in) ---
    # Setting `project` or `job_id` routes output through `specter.jobs`
    # instead of the flat output_dir/filename layout above: the directory
    # becomes output_dir/[project/]tiltseries/J00N/, numbered and with a
    # job.json recording the full parameter set, git commit and status.
    # Neither is required -- leaving both unset keeps today's exact flat
    # behavior.
    project: str | None = project_setting("tiltseries")
    job_id: str | None = job_id_setting()


TILT_SERIES_HELP: dict[str, str] = help_of(TiltSeriesConfig)


def tilt_series_angles(config: TiltSeriesConfig) -> list[float]:
    """
    The tilt angles of a series in degrees, in acquisition order.

    Parameters
    ----------
    config : TiltSeriesConfig
        Its ``tilt_angles`` when set, else ``n_tilts`` evenly spaced angles
        ordered by ``tilt_scheme``.

    Returns
    -------
    list of float
        One angle per tilt.

    Raises
    ------
    ValueError
        If ``tilt_angles`` is empty, holds something other than angles between
        -90 and 90 degrees, or is set beside a changed ``min_tilt_angle``,
        ``max_tilt_angle``, ``n_tilts`` or ``tilt_scheme``.
    """
    given = config.tilt_angles
    if given is None:
        import torch  # deferred: the CLI starts without it

        angles = torch.linspace(
            config.min_tilt_angle, config.max_tilt_angle, config.n_tilts
        ).tolist()
        if config.tilt_scheme == "dose_symmetric":
            # Rounded, so that float32 spacing does not decide which of a
            # +/- pair comes first.
            angles.sort(key=lambda a: (round(abs(a), 3), a < 0))
        return angles

    # A value equal to its default cannot be told from an unset one, and the
    # shipped config spells the defaults out, so only a changed value conflicts.
    replaced = ("min_tilt_angle", "max_tilt_angle", "n_tilts", "tilt_scheme")
    changed = [
        f.name
        for f in fields(config)
        if f.name in replaced and getattr(config, f.name) != f.default
    ]
    if changed:
        raise ValueError(
            f"tilt_angles lists every tilt, so {', '.join(changed)} cannot be set "
            "beside it: remove one or the other."
        )
    try:
        parts = given.split(",") if isinstance(given, str) else given
        angles = [float(a) for a in parts]
    except (TypeError, ValueError):
        angles = []
    if not angles or not all(math.isfinite(a) and abs(a) < 90 for a in angles):
        raise ValueError(
            f"tilt_angles={given!r} is invalid: must be one or more angles between "
            "-90 and 90 degrees, separated by commas."
        )
    return angles
