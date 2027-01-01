"""`specter match tiltseries`: measure a recorded tilt series, write the configs that simulate it.

The measurements are `specter.match`'s; this module decides between them,
turns them into a `TomogramConfig` and a `TiltSeriesConfig`, and says in the
report where each value came from.
"""

from __future__ import annotations

import dataclasses
import glob
import logging
import math
import os
import shlex
import shutil
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import specter
from specter.config import (
    TiltSeriesConfig,
    TiltSeriesMatchConfig,
    TomogramConfig,
    load_config,
    validate_config,
)
from specter.detectors import dqe0_for_detector
from specter.devices import parse_device, resolve_available_device
from specter.match import (
    LossLaw,
    Mdoc,
    SlabThickness,
    back_project,
    detected_dose_from_noise,
    dumps_toml,
    filler_from_contrast,
    fit_loss_law,
    mean_counts,
    read_defocus,
    read_mdoc,
    slab_thickness,
    specimen_contrast,
)
from specter.potential import INELASTIC_MFP_PROTEIN_A, ice_inelastic_mfp
from specter.progress import console, section
from specter.random_seed import derive_seed
from specter.specimen._filler_tables import CRYOETSIM_RIBOSOME_CODES

from ._common import _tracked_output_dir

#: Volume fraction of macromolecule the CryoETSim filler packs to at the budget
#: below (333 mg/mL at 1.35 g/cm^3), for the simulated specimen's attenuation.
_PACKED_FRACTION = 0.247
#: The largest filler budget `specter build tomogram` takes.
_FILLER_OCCUPANCY = 1.0
#: Filler fractions simulated to calibrate the crowding. The contrast peaks near
#: 0.3; the last packs until nothing more fits.
_TRIAL_FILLERS = (0.0, 0.03, 0.1, 0.3, _FILLER_OCCUPANCY)
#: Written for a specimen no different from a packed one: about what the packer
#: reaches. The budget itself would weigh a dataset's draws towards packed ones.
_PACKED_FILLER = 0.4
#: The one simulated for every series, and how many series at most.
_TRIAL_SHARED = 0.1
_TRIAL_SERIES = 10
#: Voxels across a trial's field at most, and the voxel its tomogram has (A).
_TRIAL_FIELD = 768
_TRIAL_VOXEL_A = 10.0
#: Empty space on each side of a trial's specimen, Angstrom.
_TRIAL_MARGIN_A = 500.0
#: Agreement asked of two readings of the dose, and of the recorded one.
_DOSE_TOLERANCE = 0.25
#: Range of `detected_dose_from_noise`'s flatness that shot noise falls in.
_FLAT = (0.85, 1.15)
#: The settings that name a file of one series, `{name}` standing for it.
_INPUTS = ("stack_path", "mdoc_path", "tilt_path", "tomogram_path", "defocus_path")
#: Phosphorus atoms above which a structure is taken for a ribosome.
_RIBOSOME_PHOSPHORUS = 1000


#: What the report says no measurement covers.
_NOT_MEASURED = (
    "Which molecules surround the targets, and how many targets there are. The filler is a generic cytosol, and the copies are a setting.",
    "What else the field holds: membranes, organelles, filaments, microtubules, gold beads and carbon film. None is added. The tomogram config takes a table for each.",
    "Bending of the specimen under the beam, and errors of the tilt alignment. Neither is simulated.",
    "The reconstruction. Reconstruct the simulated series with the software, filter and voxel size of the real one.",
)

#: What it says as well when the crowding was not measured.
_CROWDING_ASSUMED = (
    "How crowded the specimen is. The filler packs as densely as it can, as in a "
    "cell's cytosol, which is far too dense for a purified or dilute sample. Pass "
    "--measure_crowding with a tomogram."
)


@dataclass
class TiltSeriesMatchReport:
    """What `run_match_tiltseries` measured and decided.

    Lengths are in Angstrom, doses in electrons per square Angstrom per tilt
    and angles in degrees. ``angles``, ``detected`` and ``noise_dose`` follow
    the acquisition order; ``noise_dose`` is NaN for tilts it was not read at.
    ``filler`` is the ``filler_occupancy_fraction`` written and ``contrast``
    the specimen's measured contrast, None when it was not measured.
    ``sources`` says where each written value came from.
    """

    angles: list[float]
    detected: list[float]
    noise_dose: list[float]
    dose: float
    recorded_dose: float | None
    thickness: float
    slab: SlabThickness | None
    law: LossLaw | None
    attenuation_length: float
    defocus: float
    pixel_size: float
    voltage: float
    protein_mfp: float
    frames: float | None = None
    filler: float = _FILLER_OCCUPANCY
    contrast: float | None = None
    excluded_filler: list[str] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    tomogram_config: str = ""
    tiltseries_config: str = ""


def run_match_tiltseries(config: TiltSeriesMatchConfig) -> TiltSeriesMatchReport:
    """
    Derive a tomogram and a tilt-series config that match a recorded series.

    Parameters
    ----------
    config : TiltSeriesMatchConfig
        Run configuration. Validated before any file is read.

    Returns
    -------
    TiltSeriesMatchReport
        Also written to the run directory as ``matched_tomogram.toml``,
        ``matched_tiltseries.toml``, ``match_report.md`` and
        ``match_report.png``.

    Raises
    ------
    ValueError
        If the images cannot be given tilt angles or a pixel size, or if
        neither the dose, the thickness nor the defocus can be found.
    """
    validate_config(config)
    _require_tomogram(config)
    specter.set_verbosity(logging.INFO)
    with _tracked_output_dir(config, "match_tiltseries") as out_dir:
        os.makedirs(out_dir, exist_ok=True)
        report = _measure(config)
        report.excluded_filler = _excluded_filler(config, report.warnings)
        if config.measure_crowding:
            _match_crowding(config, {"": report}, out_dir)
        _write_configs(config, report, out_dir)
        _write_report(report, out_dir)
        _print_summary(report)
    return report


def _measure(config: TiltSeriesMatchConfig) -> TiltSeriesMatchReport:
    """Everything one recorded series says about itself."""
    import mrcfile

    _require_files(config)
    warnings: list[str] = []
    sources: dict[str, str] = {}
    mdoc = read_mdoc(config.mdoc_path) if config.mdoc_path else Mdoc()
    with mrcfile.mmap(config.stack_path, mode="r", permissive=True) as mrc:
        stack = mrc.data if mrc.data.ndim == 3 else mrc.data[None]
        pixel_size = _pixel_size(config, mdoc, float(mrc.voxel_size.x), sources)
        order, angles = _acquisition_order(config, mdoc, len(stack), warnings)
        section("Measuring the tilt images")
        detected, noise = _detected_doses(
            config, mdoc, stack, order, angles, pixel_size, sources, warnings
        )
    for a, d in zip(angles, detected, strict=True):
        if not d > 0:
            raise ValueError(f"the image at {a:g} degrees has no counts")

    voltage = config.voltage or mdoc.value("Voltage") or 300.0
    ice = ice_inelastic_mfp(voltage)
    if config.inelastic_mfp_specimen:
        protein = float(config.inelastic_mfp_specimen)
        sources["protein_mfp"] = "--inelastic_mfp_specimen"
    else:
        protein = ice * INELASTIC_MFP_PROTEIN_A / ice_inelastic_mfp(300.0)
        sources["protein_mfp"] = "derived from composition, not measured"
    length = 1.0 / ((1 - _PACKED_FRACTION) / ice + _PACKED_FRACTION / protein)
    law = None
    if len(angles) >= 7 and np.ptp(angles) >= 30.0:
        law = fit_loss_law(np.array(angles), np.array(detected))
    section("Measuring the specimen")
    thickness, slab = _thickness(config, law, length, sources, warnings)
    contrast = _contrast(config, slab, warnings) if config.measure_crowding else None
    dose = _incident_dose(config, angles, detected, thickness, length, sources)
    recorded = mdoc.value("ExposureDose")
    if recorded and abs(recorded / dose - 1.0) > _DOSE_TOLERANCE:
        warnings.append(
            f"The .mdoc records {recorded:.2f} e-/A^2 per tilt, "
            f"{recorded / dose:.1f} times what the images show ({dose:.2f}). "
            "The matched config uses the images'."
        )
    return TiltSeriesMatchReport(
        angles=angles,
        detected=detected,
        noise_dose=noise,
        dose=dose,
        recorded_dose=recorded,
        thickness=thickness,
        slab=slab,
        law=law,
        attenuation_length=length,
        defocus=_defocus(config, mdoc, sources, warnings),
        pixel_size=pixel_size,
        voltage=voltage,
        protein_mfp=protein,
        frames=mdoc.value("NumSubFrames"),
        contrast=contrast,
        sources=sources,
        warnings=warnings,
    )


def _require_tomogram(config: TiltSeriesMatchConfig) -> None:
    """The crowding is read from a tomogram; say so before measuring anything."""
    if config.measure_crowding and not config.tomogram_path:
        raise ValueError("--measure_crowding needs --tomogram_path")


def _require_files(config: TiltSeriesMatchConfig) -> None:
    """Name the first input that does not exist, before any is read."""
    for name in _INPUTS:
        value = getattr(config, name)
        if value is not None and not os.path.isfile(value):
            raise ValueError(f"{name}={value!r} does not exist")


def _pixel_size(
    config: TiltSeriesMatchConfig, mdoc: Mdoc, header: float, sources: dict[str, str]
) -> float:
    """The stack's pixel size, from the setting, the .mdoc or the header."""
    for value, source in (
        (config.pixel_size, "--pixel_size"),
        (mdoc.value("PixelSpacing"), ".mdoc"),
        (header if 0.2 < header < 50.0 and header != 1.0 else None, "stack header"),
    ):
        if value:
            sources["pixel_size"] = source
            return float(value)
    raise ValueError(
        "no pixel size: the .mdoc has none and the stack's header is unset. "
        "Pass --pixel_size."
    )


def _acquisition_order(
    config: TiltSeriesMatchConfig, mdoc: Mdoc, n: int, warnings: list[str]
) -> tuple[list[int], list[float]]:
    """Index into the stack and tilt angle of each image, in acquisition order."""
    recorded = mdoc.floats("TiltAngle")
    if config.tilt_path is None:
        if recorded is None:
            raise ValueError("no tilt angles: pass --mdoc_path or --tilt_path")
        if len(recorded) != n:
            raise ValueError(
                f"the .mdoc lists {len(recorded)} tilts and the stack holds {n} "
                "images: pass --tilt_path with the stack's own angles"
            )
        return list(range(n)), [round(a, 2) + 0.0 for a in recorded]
    given = np.loadtxt(config.tilt_path, ndmin=1, usecols=0)
    if len(given) != n:
        raise ValueError(
            f"{config.tilt_path} lists {len(given)} angles and the stack holds {n} images"
        )
    if recorded is None:
        warnings.append(
            "No .mdoc: the stack is taken to be in acquisition order. Damage "
            "accumulates in that order, so a sorted stack needs its .mdoc."
        )
        return list(range(n)), [float(a) for a in given]
    distance = np.abs(np.asarray(recorded)[None] - given[:, None])
    rank = distance.argmin(1)
    if distance.min(1).max() > 1.0 or len(set(rank.tolist())) != n:
        raise ValueError(
            "the angles in --tilt_path do not match the .mdoc's one to one "
            "within 1 degree"
        )
    if len(recorded) > n:
        warnings.append(
            f"{len(recorded) - n} of the {len(recorded)} recorded tilts are not in "
            "the stack. The simulation leaves out their exposure, and so "
            "understates the damage at the tilts after them."
        )
    order = np.argsort(rank)
    return [int(i) for i in order], [round(float(given[i]), 2) + 0.0 for i in order]


def _detected_doses(
    config: TiltSeriesMatchConfig,
    mdoc: Mdoc,
    stack: np.ndarray,
    order: list[int],
    angles: list[float],
    pixel_size: float,
    sources: dict[str, str],
    warnings: list[str],
) -> tuple[list[float], list[float]]:
    """Detected dose of every tilt, and the noise's reading of it near zero tilt."""
    means = np.array([mean_counts(stack[i]) for i in order])
    near = np.argsort(np.abs(angles), kind="stable")[:3]
    noise = np.full(len(order), math.nan)
    flatness = []
    for i in near:
        noise[i], flat = detected_dose_from_noise(stack[order[i]], pixel_size)
        flatness.append(flat)
    flat = float(np.median(flatness))
    noise_ok = _FLAT[0] <= flat <= _FLAT[1]
    scale = config.counts_per_electron or mdoc.value("CountsPerElectron")
    from_noise = float(np.median(noise[near] / means[near]))
    if not scale:
        if not noise_ok:
            raise ValueError(
                "the dose cannot be read: there is no --counts_per_electron, and the "
                f"image noise is not flat near Nyquist (ratio {flat:.2f}), so the "
                "stack was filtered, binned or resampled. Pass the unprocessed stack."
            )
        sources["dose"] = "image noise"
        return [float(d) for d in means * from_noise], [float(d) for d in noise]
    detected = means / scale / pixel_size**2
    ratio = float(np.median(noise[near] / detected[near]))
    sources["dose"] = "image counts"
    if not noise_ok:
        warnings.append(
            f"The image noise is not flat near Nyquist (ratio {flat:.2f}): the stack "
            "looks filtered, binned or resampled, so the counts could not be checked "
            "against it."
        )
    elif abs(ratio - 1.0) <= _DOSE_TOLERANCE:
        sources["dose"] = f"image counts, confirmed by the noise (ratio {ratio:.2f})"
    else:
        warnings.append(
            f"The counts give {np.median(detected[near]):.2f} detected e-/A^2 near zero "
            f"tilt and the image noise {np.median(noise[near]):.2f}. The noise needs no "
            "calibration, so it is used: the counts per electron look wrong."
        )
        sources["dose"] = "image noise"
        detected = means * from_noise
    return [float(d) for d in detected], [float(d) for d in noise]


def _thickness(
    config: TiltSeriesMatchConfig,
    law: LossLaw | None,
    length: float,
    sources: dict[str, str],
    warnings: list[str],
) -> tuple[float, SlabThickness | None]:
    """The specimen's thickness, from the setting, the tomogram or the losses."""
    if config.thickness:
        sources["thickness"] = "--thickness"
        return float(config.thickness), None
    if config.tomogram_path:
        import mrcfile

        device = parse_device(resolve_available_device(config.device)).primary
        with mrcfile.mmap(config.tomogram_path, mode="r", permissive=True) as mrc:
            voxel = _tomogram_voxel(config, float(mrc.voxel_size.x))
            slab = slab_thickness(mrc.data, voxel, device=str(device))
        if slab is not None:
            sources["thickness"] = "tomogram"
            if law is not None and law.path * length > 2.5 * slab.thickness:
                warnings.append(
                    f"The tomogram gives {slab.thickness / 10:.0f} nm and the losses "
                    f"with tilt {law.path * length / 10:.0f} nm. Ice and coating "
                    "rarely explain so large a difference: check the faces of the "
                    "specimen in the tomogram, and pass --thickness if they are "
                    "further apart."
                )
            return slab.thickness, slab
        warnings.append(
            "No clear slab with empty space above and below was found in the tomogram, "
            "so its thickness was not measured from it."
        )
    if law is not None and law.path > 0:
        sources["thickness"] = "losses with tilt"
        warnings.append(
            "The thickness comes from how the counts fall with tilt. Ice and coating "
            "absorb too, so it is an upper bound: on 20 lamellae it read 1.2 to 2.0 "
            "times the thickness their tomograms show. Pass --tomogram_path."
        )
        return law.path * length, None
    raise ValueError("no thickness: pass --tomogram_path or --thickness")


def _tomogram_voxel(config: TiltSeriesMatchConfig, header: float) -> float:
    """The real tomogram's voxel size, from the setting or its header."""
    voxel = config.tomogram_voxel_size or header
    if not 2.0 < voxel < 100.0:
        raise ValueError(
            f"the tomogram's header gives a voxel size of {voxel:g} A: "
            "pass --tomogram_voxel_size"
        )
    return voxel


def _contrast(
    config: TiltSeriesMatchConfig, slab: SlabThickness | None, warnings: list[str]
) -> float | None:
    """The recorded specimen's contrast with the empty space around it."""
    import mrcfile

    assert config.tomogram_path is not None  # _require_tomogram
    device = str(parse_device(resolve_available_device(config.device)).primary)
    with mrcfile.mmap(config.tomogram_path, mode="r", permissive=True) as mrc:
        voxel = _tomogram_voxel(config, float(mrc.voxel_size.x))
        if voxel > 60.0:
            raise ValueError(
                "--measure_crowding needs a tomogram of 60 A voxels or finer"
            )
        contrast = specimen_contrast(mrc.data, voxel, slab, device)
    if contrast is None:
        warnings.append(
            "The crowding was not measured: the tomogram shows no specimen with "
            "empty space above and below it."
        )
    return contrast


def _match_crowding(
    config: TiltSeriesMatchConfig,
    reports: dict[str, TiltSeriesMatchReport],
    out_dir: str,
) -> None:
    """Set each report's filler from its contrast and trial simulations."""
    measured = {n: r for n, r in reports.items() if r.contrast is not None}
    if not measured:
        return
    contrasts = {n: r.contrast for n, r in measured.items() if r.contrast is not None}
    names = sorted(measured, key=lambda n: measured[n].thickness)
    if len(names) > _TRIAL_SERIES:
        picks = np.linspace(0, len(names) - 1, _TRIAL_SERIES).round().astype(int)
        names = [names[i] for i in picks]
    median = float(np.median([measured[n].thickness for n in names]))
    trials: list[tuple[str, float, float]] = []

    def trial(name: str, filler: float) -> float:
        section(f"Trial: {name} filler {filler:g}".replace(":  ", ": "))
        contrast = _trial_contrast(config, measured[name], filler, median, out_dir)
        trials.append((name, filler, contrast))
        return contrast

    # One series is simulated at every filler, for how the contrast grows. The
    # others are simulated once, for what their defocus, dose, tilts and
    # thickness make of it.
    first = names[len(names) // 2]
    curve = [(filler, trial(first, filler)) for filler in _TRIAL_FILLERS]
    shared = dict(curve)[_TRIAL_SHARED]
    for name in names:
        report = measured[name]
        contrast = contrasts[name]
        reference = shared if name == first else trial(name, _TRIAL_SHARED)
        report.contrast = contrast
        filler = filler_from_contrast(contrast, reference, curve, _TRIAL_SHARED)
        report.filler = _PACKED_FILLER if filler is None else round(filler, 4)
        report.sources["filler"] = (
            f"contrast {contrast:.2f} with the empty space; {reference:.2f} in a "
            f"simulation of filler {_TRIAL_SHARED:g}"
        )
        if filler is None:
            report.sources["filler"] += ", as much as in a packed specimen"
            report.warnings.append(
                "The specimen is crowded, but how crowded is not measured: its "
                "contrast is that of a specimen packed until nothing more fits, "
                "which a filler of about 0.15 to 0.2 shows as well. It is written as packed."
            )
        top = max(c for _, c in curve) * reference / shared
        if contrast > 1.25 * top:
            report.warnings.append(
                f"The specimen's contrast ({contrast:.2f}) is beyond that of the "
                f"densest filler ({top:.2f}). Something other than crowding raises "
                "it: membranes, a denoised or iterative reconstruction, or stronger "
                "particles."
            )
    with open(os.path.join(out_dir, "crowding_trials.csv"), "w") as fh:
        fh.write("series,filler_occupancy_fraction,contrast\n")
        for name, filler, contrast in trials:
            fh.write(f"{name},{filler:g},{contrast:.4f}\n")


def _trial_contrast(
    config: TiltSeriesMatchConfig,
    base: TiltSeriesMatchReport,
    filler: float,
    median_thickness: float,
    out_dir: str,
) -> float:
    """Contrast of a simulation of `base` holding `filler`, reconstructed here."""
    import mrcfile

    from ._tiltseries import run_tilt_series

    if filler == 0.0 and not config.targets:
        return 0.0  # ice alone
    where = os.path.join(out_dir, "trial")
    os.makedirs(where, exist_ok=True)
    field_size = min(config.field_size, _TRIAL_FIELD)
    trial = dataclasses.replace(base, filler=filler, sources={}, warnings=[])
    copies = base.thickness / median_thickness * (field_size / config.field_size) ** 2
    small = dataclasses.replace(config, field_size=field_size)
    _write_configs(small, trial, where, copies, build_dir=where)
    tomogram = load_config(trial.tomogram_config, TomogramConfig)
    series = dataclasses.replace(
        load_config(trial.tiltseries_config, TiltSeriesConfig),
        output_dir=where,
        device=config.device,
        seed=derive_seed(config.seed or 0, round(filler * 1000)) % 2**31,
    )
    run_tilt_series(series, tomogram_config=tomogram)
    stack = mrcfile.read(os.path.join(where, f"{series.filename}.mrcs"))
    shutil.rmtree(where)
    device = str(parse_device(resolve_available_device(config.device)).primary)
    assert series.voxel_size is not None
    voxel = max(_TRIAL_VOXEL_A, series.voxel_size)
    volume = back_project(
        stack,
        np.array(base.angles),
        series.voxel_size,
        voxel,
        base.thickness + 2 * _TRIAL_MARGIN_A,
        device,
    )
    middle = volume.shape[0] / 2.0
    flat = SlabThickness(
        base.thickness, base.thickness, base.thickness, 0.0, (middle, 0.0, 0.0)
    )
    contrast = specimen_contrast(volume, voxel, flat, device)
    assert contrast is not None
    console.print(f"  contrast {contrast:.2f}")
    return contrast


def _incident_dose(
    config: TiltSeriesMatchConfig,
    angles: list[float],
    detected: list[float],
    thickness: float,
    length: float,
    sources: dict[str, str],
) -> float:
    """The dose that leaves the simulated detector with the counts recorded."""
    a, d = np.abs(np.asarray(angles)), np.asarray(detected)
    flat = a <= max(15.0, float(a.min()))
    loss = np.exp(-thickness / length / np.cos(np.radians(a[flat])))
    model = None if config.detector_model == "unknown" else config.detector_model
    sources["dose"] += ", corrected for the specimen's losses"
    return float(np.median(d[flat] / loss)) / dqe0_for_detector(model)


def _defocus(
    config: TiltSeriesMatchConfig,
    mdoc: Mdoc,
    sources: dict[str, str],
    warnings: list[str],
) -> float:
    """The defocus, from the setting or the .mdoc's target."""
    if config.defocus:
        sources["defocus"] = "--defocus"
        return float(config.defocus)
    if config.defocus_path:
        sources["defocus"] = "CTF fit, median over the tilts"
        return float(np.median(read_defocus(config.defocus_path)))
    target = mdoc.value("TargetDefocus")
    if not target:
        raise ValueError("no defocus: pass --defocus from a CTF fit of the series")
    sources["defocus"] = ".mdoc target"
    warnings.append(
        f"The defocus is the .mdoc's target ({abs(target):g} um), not a "
        "measurement. Pass --defocus or --defocus_path from a CTF fit."
    )
    return abs(target) * 1e4


def _targets(config: TiltSeriesMatchConfig) -> list[tuple[str, int]]:
    """Each target and its copies: ``code``, or ``code:copies``."""
    value = config.targets
    names = value.split(",") if isinstance(value, str) else list(value or [])
    targets = []
    for name in (n.strip() for n in names if n.strip()):
        source, colon, copies = name.rpartition(":")
        if colon and copies.isdigit():
            if int(copies) == 0:
                raise ValueError(f"targets: {name!r} asks for no copies")
            targets.append((source, int(copies)))
        else:
            targets.append((name, config.target_copies))
    return targets


def _excluded_filler(config: TiltSeriesMatchConfig, warnings: list[str]) -> list[str]:
    """Filler species that would be unlabelled copies of a target."""
    from specter.pdb import PDB

    targets = [source for source, _ in _targets(config)]
    excluded = {t.upper() for t in targets if len(t) == 4}
    for target in targets:
        pdb = PDB(target, compute_atom_species=False)
        if int((pdb.atomic_numbers == 15).sum()) > _RIBOSOME_PHOSPHORUS:
            excluded |= set(CRYOETSIM_RIBOSOME_CODES)
            warnings.append(
                f"{target} looks like a ribosome, so the {len(CRYOETSIM_RIBOSOME_CODES)} "
                "ribosomes and subunits of the filler table are left out: they would "
                "be unlabelled copies of the target."
            )
            break
    return sorted(excluded)


def _write_configs(
    config: TiltSeriesMatchConfig,
    report: TiltSeriesMatchReport,
    out_dir: str,
    copies_scale: float = 1.0,
    build_dir: str | None = None,
) -> None:
    """Write both TOML files and record their paths in `report`."""
    voxel = config.voxel_size or 2.0 * report.pixel_size
    nz = max(2, 2 * round(report.thickness / voxel / 2.0))
    steepest = float(math.ceil(max(abs(a) for a in report.angles)))
    header = "\n".join(
        ["Written by `specter match tiltseries`."]
        + [f"{name}: {source}" for name, source in report.sources.items()]
    )
    packed = report.filler > 0
    tomogram: dict[str, dict[str, Any]] = {
        "specimen": {
            "target_shape": [nz, config.field_size, config.field_size],
            "voxel_size": voxel,
            "clip_axes": [True, True, True],
            "max_tilt_angle": steepest,
            "tilt_axis": "y",
            "filler_occupancy_fraction": report.filler if packed else None,
        },
        "targets": {
            "targets": [
                {"pdb_source": t, "n_copies": max(1, round(n * copies_scale))}
                for t, n in _targets(config)
            ]
        },
        "filler": {
            "filler_from_cryoetsim": packed,
            "filler_table_exclude": (report.excluded_filler or None)
            if packed
            else None,
        },
        "output": {"output_dir": build_dir},
    }
    known = config.detector_model != "unknown"
    series: dict[str, dict[str, Any]] = {
        "specimen": {"voxel_size": voxel},
        "microscope": {
            "voltage": report.voltage,
            "dose_per_tilt": round(report.dose, 3),
            "n_frames": int(report.frames)
            if report.frames and report.frames >= 1
            else None,
            "dose_envelope": True,
            "dose_envelope_target": "specimen",
        },
        "defocus": {"defocus": round(report.defocus, 1)},
        "phase_plate": {"phase_shift_rad": config.phase_shift_rad},
        "tilt_geometry": {"tilt_angles": report.angles, "tilt_axis": "y"},
        "absorption": {
            "absorption_model": "inelastic_mfp",
            "inelastic_mfp_specimen": round(report.protein_mfp, 1),
        },
        "detector": {
            "detector_model": config.detector_model if known else "none",
            "detector_pixel_size": report.pixel_size if known else None,
        },
    }
    for name, cls, tables, run in (
        (
            "matched_tomogram.toml",
            TomogramConfig,
            tomogram,
            "specter build tomogram --config matched_tomogram.toml",
        ),
        (
            "matched_tiltseries.toml",
            TiltSeriesConfig,
            series,
            "specter simulate tiltseries --config matched_tiltseries.toml "
            "--tomogram_config matched_tomogram.toml",
        ),
    ):
        fields = {f.name for f in dataclasses.fields(cls)}
        unknown = {k for table in tables.values() for k in table} - fields
        assert not unknown, f"{name}: {sorted(unknown)} are not {cls.__name__} fields"
        with open(os.path.join(out_dir, name), "w") as fh:
            fh.write(dumps_toml(tables, header=f"{header}\nRun with: {run}"))
    report.tomogram_config = os.path.join(out_dir, "matched_tomogram.toml")
    report.tiltseries_config = os.path.join(out_dir, "matched_tiltseries.toml")


def _summary_rows(report: TiltSeriesMatchReport) -> list[tuple[str, str, str]]:
    """(quantity, value, source) of everything the configs were set from."""
    s = report.sources
    rows = [
        ("Thickness", f"{report.thickness / 10:.0f} nm", s["thickness"]),
        ("Dose per tilt", f"{report.dose:.2f} e-/A^2", s["dose"]),
        ("Defocus", f"{report.defocus / 1e4:.2f} um", s["defocus"]),
        (
            "Tilts",
            f"{len(report.angles)}, {min(report.angles):.0f} to "
            f"{max(report.angles):.0f} degrees",
            "acquisition order",
        ),
        ("Recorded pixel", f"{report.pixel_size:.3f} A", s["pixel_size"]),
        (
            "Mean free path of protein",
            f"{report.protein_mfp:.0f} A",
            s["protein_mfp"],
        ),
    ]
    if report.recorded_dose:
        rows.insert(
            2,
            ("Recorded dose", f"{report.recorded_dose:.2f} e-/A^2", ".mdoc, not used"),
        )
    if report.slab is not None:
        rows.insert(
            1,
            (
                "Thickness over the field",
                f"{report.slab.low / 10:.0f} to {report.slab.high / 10:.0f} nm, "
                f"inclined {report.slab.inclination:.0f} degrees",
                "tomogram, quartiles",
            ),
        )
    if "filler" in s:
        rows.append(("Filler", f"{report.filler:.3f} of the budget", s["filler"]))
    if report.law is not None:
        rows.append(
            (
                "Everything absorbing",
                f"{report.law.path * report.attenuation_length / 10:.0f} nm",
                "losses with tilt; ice and coating included",
            )
        )
    return rows


def _write_report(report: TiltSeriesMatchReport, out_dir: str) -> None:
    """Write ``match_report.md`` and ``match_report.png``."""
    import matplotlib.pyplot as plt

    lines = [
        "# Tilt series match",
        "",
        "| Quantity | Value | Source |",
        "|---|---|---|",
    ]
    lines += [f"| {q} | {v} | {s} |" for q, v, s in _summary_rows(report)]
    if report.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report.warnings]
    missing = _NOT_MEASURED + (
        () if "filler" in report.sources else (_CROWDING_ASSUMED,)
    )
    lines += ["", "## Not measured", ""] + [f"- {item}" for item in missing]
    lines += [
        "",
        "Matching these settings does not guarantee that a particle picker which "
        "does well on the simulation does as well on the data.",
        "",
        "![Detected dose against tilt](match_report.png)",
    ]
    with open(os.path.join(out_dir, "match_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    angles = np.asarray(report.angles)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(angles, report.detected, "o", ms=5, label="Image counts")
    ax.plot(angles, report.noise_dose, "s", ms=7, mfc="none", label="Image noise")
    grid = np.linspace(angles.min(), angles.max(), 200)
    if report.law is not None:
        fall = np.exp(-report.law.path / np.cos(np.radians(grid - report.law.offset)))
        ax.plot(grid, report.law.unattenuated * fall, lw=1.5, label="Loss law, fitted")
    ax.set(
        xlabel="Tilt (degrees)", ylabel="Detected dose (e⁻/Å² per tilt)", ylim=(0, None)
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "match_report.png"), dpi=150)
    plt.close(fig)


def _print_summary(report: TiltSeriesMatchReport) -> None:
    section("Matched")
    for quantity, value, source in _summary_rows(report):
        console.print(f"  {quantity}: {value}  [dim]({source})[/dim]")
    for warning in report.warnings:
        console.print(f"  [yellow]![/yellow] {warning}")
    console.print(f"  [green]✓[/green] {report.tomogram_config}")
    console.print(f"  [green]✓[/green] {report.tiltseries_config}")


@dataclass
class TiltDatasetMatchReport:
    """
    What `run_match_tilt_dataset` measured, and what it wrote.

    ``series`` maps each series' name to its own report, ``failed`` the ones
    that could not be measured to the reason, and ``draws`` lists the written
    pairs of configs as ``(directory, series the tilts and dose came from,
    thickness in Å, defocus in Å)``.
    """

    series: dict[str, TiltSeriesMatchReport]
    failed: dict[str, str]
    draws: list[tuple[str, str, float, float]]
    script: str = ""


def _series_configs(
    config: TiltSeriesMatchConfig,
) -> dict[str, TiltSeriesMatchConfig]:
    """One single-series config per name found where `stack_path` has ``{name}``."""
    if config.stack_path.count("{name}") != 1:
        raise ValueError("--stack_path needs {name} exactly once")
    for path_name in _INPUTS[1:]:
        value = getattr(config, path_name)
        if value is not None and "{name}" not in value:
            raise ValueError(f"--{path_name} needs {{name}} too: one file per series")
    before, after = config.stack_path.split("{name}")
    found = {}
    for path in sorted(glob.glob(glob.escape(before) + "*" + glob.escape(after))):
        name = path[len(before) : len(path) - len(after)]
        if name:
            files = {k: getattr(config, k) for k in _INPUTS}
            found[name] = dataclasses.replace(
                config,
                **{k: v and v.replace("{name}", name) for k, v in files.items()},
            )
    if not found:
        raise ValueError(f"no file matches --stack_path {config.stack_path!r}")
    return found


def run_match_tilt_dataset(config: TiltSeriesMatchConfig) -> TiltDatasetMatchReport:
    """
    Derive simulations that span a dataset of recorded tilt series.

    Every series is measured as `run_match_tiltseries` measures one. Each
    pair of configs then takes its tilts and dose from one series, all of them
    in turn, and draws its thickness and defocus uniformly between the
    smallest and largest measured: a set of tomograms the recorded ones lie
    within, not copies of them.

    Parameters
    ----------
    config : TiltSeriesMatchConfig
        Run configuration, with ``{name}`` in ``stack_path`` and in every
        other path given.

    Returns
    -------
    TiltDatasetMatchReport
        Also written to the run directory: a pair of configs per tomogram
        under ``configs/``, ``simulate.sh`` to run them all,
        ``dataset_report.md`` and each series' own report under ``series/``.

    Raises
    ------
    ValueError
        If the paths name no series, or none could be measured.
    """
    validate_config(config)
    _require_tomogram(config)
    specter.set_verbosity(logging.INFO)
    singles = _series_configs(config)
    with _tracked_output_dir(config, "match_tiltseries") as out_dir:
        out_dir = os.path.abspath(out_dir)
        series: dict[str, TiltSeriesMatchReport] = {}
        failed: dict[str, str] = {}
        shared: list[str] = []
        excluded = _excluded_filler(config, shared)
        for name, single in singles.items():
            section(name)
            try:
                report = _measure(single)
            except ValueError as error:
                failed[name] = str(error)
                console.print(f"  [yellow]![/yellow] left out: {error}")
                continue
            series[name] = report
            report.excluded_filler = excluded
        if not series:
            raise ValueError(
                "no series could be measured: "
                + "; ".join(f"{n}: {e}" for n, e in failed.items())
            )
        if config.measure_crowding:
            _match_crowding(config, series, out_dir)
        for name, report in series.items():
            where = os.path.join(out_dir, "series", name)
            os.makedirs(where, exist_ok=True)
            _write_configs(singles[name], report, where)
            _write_report(report, where)
        result = TiltDatasetMatchReport(series, failed, [])
        _write_draws(config, result, out_dir)
        _write_dataset_report(result, shared, out_dir)
        section("Matched")
        console.print(f"  {len(series)} series measured, {len(failed)} left out")
        console.print(f"  [green]✓[/green] {len(result.draws)} pairs of configs")
        console.print(f"  [green]✓[/green] {result.script}")
    return result


def _write_draws(
    config: TiltSeriesMatchConfig, result: TiltDatasetMatchReport, out_dir: str
) -> None:
    """Draw and write every pair of configs, and the script that runs them."""
    seed = config.seed or 0
    rng = np.random.default_rng(seed)
    names = sorted(result.series)
    thick = np.array([result.series[n].thickness for n in names])
    defocus = np.array([result.series[n].defocus for n in names])
    fillers = [r.filler for r in result.series.values() if "filler" in r.sources]
    commands = []
    turn: list[str] = []
    for i in range(config.n_tomograms):
        if not turn:
            turn = [names[k] for k in rng.permutation(len(names))]
        source = turn.pop()
        t = float(rng.uniform(thick.min(), thick.max()))
        d = float(rng.uniform(defocus.min(), defocus.max()))
        drawn = "thickness and defocus"
        filler = _FILLER_OCCUPANCY
        if fillers:
            drawn = "thickness, defocus and filler"
            filler = round(float(rng.uniform(min(fillers), max(fillers))), 4)
        draw = dataclasses.replace(
            result.series[source],
            thickness=t,
            defocus=d,
            filler=filler,
            sources={
                "tilts and dose": f"measured on {source}",
                drawn: f"drawn from what {len(names)} series span",
            },
        )
        name = f"{i + 1:04d}"
        where = os.path.join(out_dir, "configs", name)
        os.makedirs(where, exist_ok=True)
        target = os.path.join(out_dir, "simulated", name)
        _write_configs(
            config, draw, where, t / float(np.median(thick)), build_dir=target
        )
        result.draws.append((where, source, t, d))
        commands.append(
            f"specter simulate tiltseries --config {shlex.quote(draw.tiltseries_config)}"
            f" --tomogram_config {shlex.quote(draw.tomogram_config)}"
            f" --output_dir {shlex.quote(target)}"
            f" --seed {derive_seed(seed, i) % 2**31}"
        )
    result.script = os.path.join(out_dir, "simulate.sh")
    with open(result.script, "w") as fh:
        fh.write(
            "#!/bin/bash\n# One line per tomogram: split them over devices freely.\n"
        )
        fh.write("set -e\n" + "\n".join(commands) + "\n")
    os.chmod(result.script, 0o755)


def _write_dataset_report(
    result: TiltDatasetMatchReport, shared: list[str], out_dir: str
) -> None:
    """Write ``dataset_report.md``: the series, what they span, what is missing."""
    reports = result.series
    lines = [
        "# Tilt series dataset match",
        "",
        "| Series | Thickness (nm) | Dose per tilt (e-/A^2) | Recorded dose | "
        "Defocus (um) | Filler | Tilts |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in sorted(reports.items()):
        recorded = f"{r.recorded_dose:.2f}" if r.recorded_dose else "-"
        lines.append(
            f"| {name} | {r.thickness / 10:.0f} | {r.dose:.2f} | {recorded} | "
            f"{r.defocus / 1e4:.2f} | "
            f"{f'{r.filler:.3f}' if 'filler' in r.sources else 'not measured'} | "
            f"{len(r.angles)}, {min(r.angles):.0f} to "
            f"{max(r.angles):.0f} |"
        )
    thick = [r.thickness / 10 for r in reports.values()]
    focus = [r.defocus / 1e4 for r in reports.values()]
    lines += [
        "",
        f"The {len(result.draws)} pairs of configs take their tilts and dose from one "
        "series each, all in turn. Thickness is drawn uniformly from "
        f"{min(thick):.0f} to {max(thick):.0f} nm and defocus from {min(focus):.2f} to "
        f"{max(focus):.2f} um.",
    ]
    fillers = [r.filler for r in reports.values() if "filler" in r.sources]
    if fillers:
        lines[-1] += (
            f" The filler is drawn from {min(fillers):.3f} to {max(fillers):.3f} of "
            "the budget; `crowding_trials.csv` holds the trials it was read from."
        )
    if len(reports) < 5:
        shared.append(
            f"Only {len(reports)} series were measured. The simulations span no more "
            "than they do."
        )
    notes = dict.fromkeys(shared)
    for name, r in sorted(reports.items()):
        for w in r.warnings:
            notes[f"{name}: {w}"] = None
    notes.update({f"{n} was left out: {why}": None for n, why in result.failed.items()})
    if notes:
        lines += ["", "## Warnings", ""] + [f"- {n}" for n in notes]
    missing = _NOT_MEASURED + (() if fillers else (_CROWDING_ASSUMED,))
    lines += ["", "## Not measured", ""] + [f"- {item}" for item in missing]
    with open(os.path.join(out_dir, "dataset_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
