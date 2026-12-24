"""CTFRefinementConfig: parameters for per-micrograph CTF refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from specter.options import EwaldSphereSign, ImageUnits

from ._common_fields import job_id_setting
from ._field import help_of, setting


@dataclass
class CTFRefinementConfig:
    """Parameters for per-micrograph astigmatism refinement.

    Drives `specter.pipelines.run_ctf_refinement` (the `specter refine ctf`
    command). Nothing here names an optimiser: the fit is Newton's method,
    whose steps are set by the data.
    """

    # --- Data ---
    cs_path: str = setting(
        help="CryoSPARC .cs file the two half maps were reconstructed from.",
        check="existing_file",
    )
    images_path: str = setting(
        help="Particle stack (.mrc/.mrcs) in the .cs file's row order.",
        check="existing_file",
    )
    # Each half is refined against its own map, so the halves stay independent.
    map_A: str = setting(
        help=(
            "Half map A, unfiltered (volume_A.mrc of a `specter reconstruct "
            "particles` run). Half A's particles are refined against it alone, so "
            "the half-map FSC stays a fair measure afterwards."
        ),
        check="existing_file",
    )
    map_B: str = setting(
        help="Half map B (volume_B.mrc), for half B's particles.",
        check="existing_file",
    )
    dose: float = setting(
        help="Total fluence per image in e-/Angstrom^2, as in the reconstruction.",
        check="positive",
    )
    max_resolution: float = setting(
        help=(
            "Finest resolution fitted, in Angstrom. Use about the half maps' "
            "resolution: beyond it they hold no signal to compare against."
        ),
        check="positive",
    )
    image_units: ImageUnits = setting(
        "normalized",
        help=(
            "What images_path's values are: 'normalized' (a CryoSPARC/RELION "
            "stack) or 'counts' (electrons per pixel)."
        ),
    )
    address_by_blob_idx: bool = setting(
        False,
        help=(
            "Read images_path at the .cs file's blob/idx instead of by row, for a "
            "stack that is not in row order (a CryoSPARC restack)."
        ),
    )
    n_particles: int | None = setting(
        None,
        help="Use only the first N particles of each half, for a quick check.",
        check="positive",
    )
    ctf_groups: Literal["micrograph", "exposure_group"] = setting(
        "micrograph",
        help=(
            "What shares one astigmatism correction: micrograph "
            "(location/micrograph_uid, else motion/path) or exposure_group "
            "(ctf/exp_group_id)."
        ),
    )

    # --- Compute ---
    device: str = setting(
        "cuda",
        help=(
            "cpu | cuda | cuda:N | a bare GPU index | two GPU indices (0,1), one "
            "per half. On one device the halves share it."
        ),
    )

    # --- Output & job tracking ---
    output_dir: str | None = setting(
        None,
        help=(
            "Root of the numbered job tree. Unset: $SPECTER_JOBS_DIR, or without it the project root found by "
            "walking up from cwd for a .specter marker."
        ),
    )
    project: str | None = setting(
        None, help="Project folder the run is filed under, inside output_dir."
    )
    job_id: str | None = job_id_setting()

    # --- Advanced ---
    scattering_model: Literal[
        "multislice", "rytov", "firstborn", "projection", "ctf"
    ] = setting(
        "rytov", help="Forward model, the one the half maps were reconstructed with."
    )
    ews_curvature_sign: EwaldSphereSign = setting(
        "negative",
        help=(
            "Ewald-sphere curvature sign, the one the half maps were reconstructed "
            "with."
        ),
    )


CTF_REFINEMENT_HELP: dict[str, str] = help_of(CTFRefinementConfig)
