"""PoseRefinementConfig: parameters for per-particle pose refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from specter.options import EwaldSphereSign, ImageUnits

from ._common_fields import ParticleFileConfig, job_id_setting
from ._field import help_of, setting


@dataclass
class PoseRefinementConfig(ParticleFileConfig):
    """Parameters for per-particle rotation and shift refinement.

    Drives `specter.pipelines.run_pose_refinement` (the `specter refine poses`
    command). Nothing here names an optimiser: the fit is damped Gauss-Newton,
    whose steps are set by the data.
    """

    # --- Data ---
    images_path: str = setting(
        help="Particle stack (.mrc/.mrcs) in the particle file's row order.",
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
    cs_path: str | None = setting(
        None,
        help=(
            "CryoSPARC .cs file the two half maps were reconstructed from. This or "
            "--star_path is required."
        ),
        check="existing_file",
    )
    star_path: str | None = setting(
        None,
        help=(
            "RELION .star file in place of --cs_path, with rlnRandomSubset for the "
            "half-sets."
        ),
        check="existing_file",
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
    start_resolution: float | None = setting(
        None,
        help=(
            "Resolution the first iterations fit to, in Angstrom, widening to "
            "max_resolution. Set it (to about 8) when the poses may be more than "
            "half a degree off; poses from a converged refinement do not need it."
        ),
        check="positive",
    )

    # --- Compute ---
    device: str = setting(
        "cuda",
        help=(
            "cpu | cuda | cuda:N | a bare GPU index | a comma-separated list of GPU "
            "indices (0,1,2,3), one process each. Half A takes every other device "
            "from the first, B the rest. On one device the halves share it."
        ),
    )

    batchsize: int | None = setting(
        None,
        help=(
            "Particles per forward pass, each posed four times. Unset: 32 at a "
            "box of 432, scaled by the image area (about 6 GiB); under multislice, "
            "what fits in about 8 GiB, and at least one."
        ),
        check="positive",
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
    jacobian: Literal["finite_difference", "forward_mode"] = setting(
        "finite_difference",
        help=(
            "How the images' derivatives by the pose are computed. 'forward_mode' "
            "is automatic differentiation of the forward model: it gives the same "
            "poses and is about 2.5 times slower (more under multislice)."
        ),
    )


POSE_REFINEMENT_HELP: dict[str, str] = help_of(PoseRefinementConfig)
