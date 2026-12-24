"""TomogramReconstructionConfig: parameters for cryo-ET tomogram reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from ._common_fields import job_id_setting
from ._field import help_of, setting
from specter.options import ImageUnits


@dataclass
class TomogramReconstructionConfig:
    """Parameters for tomogram reconstruction, loaded from a TOML config file.

    Drives `specter.pipelines.run_tomogram_reconstruction` (the `specter
    reconstruct tomogram` command), which reads an AreTomo3-aligned tilt
    series, prepares it, and fits a `specter.ghostbuster.TomogramGhostbuster`.
    The poses and defocus are taken from AreTomo3's files and held fixed.
    """

    #: Keys and flags this config was first released with, still accepted.
    DEPRECATED_ALIASES: ClassVar[dict[str, str]] = {
        "tilt_series": "tilt_series_path",
        "aln_file": "aln_path",
        "ctf_file": "ctf_path",
        "dose_per_angstrom": "dose_per_tilt",
    }

    # --- Data ---
    tilt_series_path: str = setting(
        help=(
            "Tilt series (.mrc/.st), one image per tilt, in the section order "
            "the .aln file's SEC column indexes."
        ),
        check="existing_file",
    )
    aln_path: str = setting(
        help=(
            "AreTomo3 .aln alignment of the tilt series: tilt angles, tilt-axis "
            "angle and shifts. Its RawSize line sets the pixel its shifts are in."
        ),
        check="existing_file",
    )
    ctf_path: str = setting(
        help=(
            "Per-tilt defocus in CTFFIND's column layout, as AreTomo3 writes it "
            "(*_CTF.txt), one row per section of the tilt series. Its last "
            "column, dfHand, sets the defocus hand when defocus_hand is auto."
        ),
        check="existing_file",
    )
    pixel_size: float = setting(
        help="Pixel size of the tilt series in Angstrom.",
        check="positive",
    )
    # Required, so declared with the other required fields; `--help` shows it
    # under Volume.
    thickness: float = setting(
        help=(
            "Depth of the reconstructed slab in Angstrom: the specimen's "
            "thickness plus a margin."
        ),
        check="positive",
    )
    image_units: ImageUnits = setting(
        "counts",
        help=(
            "What the tilt series' values are: 'counts' (electrons per pixel, "
            "as a motion-corrected stack holds them) or 'normalized' (zero mean "
            "and unit variance per image, mapped back to counts from "
            "dose_per_tilt)."
        ),
    )
    dose_per_tilt: float | None = setting(
        None,
        help=(
            "Electron dose per tilt in e-/Angstrom^2. Unset: each tilt's dose is "
            "read off its own mean counts, which makes the reconstructed "
            "potential relative to the specimen's mean and needs no dose "
            "calibration. Required with image_units 'normalized'."
        ),
        check="positive",
    )
    voltage: float = setting(
        300.0, help="Accelerating voltage in kV.", check="positive"
    )
    cs: float = setting(2.7, help="Spherical aberration in mm.", check="non_negative")
    # Which way the defocus runs with depth is a property of the dataset's
    # geometry, not of the physics; the wrong one is worse than no depth
    # correction at all (CZII 10440 and EMPIAR-10988 both need "positive").
    defocus_hand: Literal["auto", "negative", "positive"] = setting(
        "auto",
        help=(
            "Which way the defocus runs with depth: auto reads it from the CTF "
            "file's dfHand column (-1 is positive); negative or positive set it. "
            "The wrong hand scores below a model with no depth at all."
        ),
    )

    # --- Volume ---
    voxel_size: float | None = setting(
        None,
        help=(
            "Voxel size of the reconstruction in Angstrom; the tilt series is "
            "Fourier-binned to it. Unset: the tilt series' own pixel size."
        ),
        check="positive",
    )
    extend: bool = setting(
        True,
        help=(
            "Reconstruct a volume wide enough to hold every ray that reaches "
            "the detector, rather than one as wide as the images with the loss "
            "masked to what it explains. The written volume is the part under "
            "the images either way."
        ),
    )

    # --- Prior and solver ---
    smoothness: float = setting(
        1.0,
        help=(
            "Weight of the quadratic gradient prior. The data alone do not "
            "determine a tomogram; choose the weight per dataset by fitting one "
            "half of the dose and scoring the other (3 suited CZII 10440 at "
            "10 A per voxel, 0.3 the lower-dose EMPIAR-10988 at 5 A)."
        ),
        check="non_negative",
    )
    tv_weight: float = setting(
        0.0,
        help=(
            "Weight of the edge-preserving total-variation prior. It restores "
            "part of the missing wedge and suppresses solvent noise, and "
            "removes fine detail: at 5 A per voxel it halved the 20-10 A signal. "
            "0 disables it."
        ),
        check="non_negative",
    )
    tv_delta: float = setting(
        0.02,
        help=(
            "Gradient, in volts per voxel, below which the total-variation "
            "prior is quadratic and above which it grows linearly."
        ),
        check="positive",
    )
    iterations: int = setting(
        100,
        help=(
            "Conjugate-gradient iterations, a maximum: the solve stops once it "
            "no longer lowers its objective. About 20 suffice with the "
            "quadratic prior alone; the total-variation prior needs 150-200."
        ),
        check="positive",
    )

    # --- Large volumes ---
    strips: int = setting(
        1,
        help=(
            "Solve the volume in this many strips along the tilt axis, for a "
            "volume too large for one device. With several devices the strips "
            "run one per device."
        ),
        check="positive",
    )
    max_voxels: float | None = setting(
        None,
        help=(
            "Choose the number of strips so that none holds more than this "
            "many voxels (240e6 fits a 46 GB device under Rytov). Overrides "
            "strips."
        ),
        check="positive",
    )

    # --- Sanity check ---
    test_run: bool = setting(
        False,
        help=(
            "Run a short fit on images binned by bin_factor, to check the "
            "inputs and geometry before the full run. Writes only job.json."
        ),
    )
    bin_factor: int = setting(4, help="Binning of the test run.", check="positive")

    # --- Compute ---
    device: str = setting(
        "cuda",
        help=(
            "Where to fit: 'cuda', 'cuda:<i>', a comma-separated list of GPU "
            "indices (several devices take one strip each), or 'cpu'."
        ),
    )
    tilt_batch: int = setting(
        8,
        help=(
            "Tilts predicted per forward pass. The result does not depend on "
            "it; device memory grows with it."
        ),
        check="positive",
    )

    # --- Output & job tracking ---
    project: str | None = setting(
        None,
        help=(
            "Name for a group of jobs. Optional: every run is numbered and gets "
            "a job.json regardless; this only adds a project segment to the "
            "path."
        ),
    )
    job_id: str | None = job_id_setting()
    output_dir: str | None = setting(
        None,
        help=(
            "The directory this run writes under, the root of the numbered "
            "job tree ([<project>/]tomogram_reconstructions/J00N/). Defaults "
            "to $SPECTER_JOBS_DIR, or without it to the project root found by walking up from cwd for a .specter "
            "marker."
        ),
    )

    # --- Advanced ---
    scattering_model: Literal["rytov", "firstborn", "projection", "ctf"] = setting(
        "rytov",
        help=(
            "Forward model. rytov follows each voxel's defocus through the "
            "specimen and across the tilted field; projection and ctf give "
            "each image one defocus. Multislice is not offered: it matched "
            "rytov to 0.2% on a 180 nm specimen and is far slower."
        ),
    )
    alpha: float = setting(
        0.07,
        help=(
            "Amplitude contrast. 0.07 reproduced the inelastic loss of a "
            "1000 A ice slab on CZII 10440."
        ),
        range=(0.0, 1.0),
    )
    flat_field: float = setting(
        600.0,
        help=(
            "Divide each tilt by a Gaussian-smoothed copy of itself of this "
            "width in Angstrom, then restore its mean, so that uneven "
            "illumination is not reconstructed as density. 0 disables it. Only "
            "with image_units 'counts'."
        ),
        check="non_negative",
    )


TOMOGRAM_RECONSTRUCTION_HELP: dict[str, str] = help_of(TomogramReconstructionConfig)
