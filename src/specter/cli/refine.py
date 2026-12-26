"""`specter refine` command group."""

from __future__ import annotations

import rich_click as click

from specter.config import (
    CTF_REFINEMENT_HELP,
    POSE_REFINEMENT_HELP,
    CTFRefinementConfig,
    PoseRefinementConfig,
)

from ._click_options import CONTEXT_SETTINGS, build_config_command, load_cli_config

# (panel title, field names) for `specter refine ctf`, basic first.
_REFINE_CTF_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Data",
        [
            "cs_path",
            "star_path",
            "images_path",
            "map_A",
            "map_B",
            "dose",
            "max_resolution",
            "image_units",
            "address_by_blob_idx",
            "n_particles",
            "ctf_groups",
        ],
    ),
    (
        "Terms",
        [
            "astigmatism",
            "beam_tilt",
            "trefoil",
            "tetrafoil",
            "from_zero",
        ],
    ),
    ("Compute", ["device"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Advanced", ["scattering_model", "ews_curvature_sign"]),
]

# (panel title, field names) for `specter refine poses`, basic first.
_REFINE_POSES_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Data",
        [
            "cs_path",
            "star_path",
            "images_path",
            "map_A",
            "map_B",
            "dose",
            "max_resolution",
            "start_resolution",
            "image_units",
            "address_by_blob_idx",
            "n_particles",
        ],
    ),
    ("Compute", ["device", "batchsize"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Advanced", ["scattering_model", "ews_curvature_sign", "jacobian"]),
]


def _ctf_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter refine ctf`."""
    from specter.pipelines import run_ctf_refinement

    settings = load_cli_config(CTFRefinementConfig, config)
    try:
        run_ctf_refinement(settings)
    except ValueError as exc:  # the input's fault; a failed half is a RuntimeError
        raise click.ClickException(str(exc)) from exc


def _poses_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter refine poses`."""
    from specter.pipelines import run_pose_refinement

    run_pose_refinement(load_cli_config(PoseRefinementConfig, config))


def build_refine_group() -> click.RichGroup:
    """Build the `refine` command group and its subcommands."""
    group = click.RichGroup(
        name="refine",
        help="Refine imaging parameters against a reconstruction.",
        context_settings=CONTEXT_SETTINGS,
    )
    group.add_command(
        build_config_command(
            "ctf",
            CTFRefinementConfig,
            CTF_REFINEMENT_HELP,
            _REFINE_CTF_GROUPS,
            _ctf_callback,
            summary="Refine astigmatism and aberrations against the half maps.",
            help="Takes the particles and the two half maps of a `specter "
            "reconstruct particles` run, and refines one astigmatism correction "
            "per micrograph. Each term has a flag: --beam_tilt, --trefoil and "
            "--tetrafoil add one set per exposure group, and --astigmatism false "
            "leaves astigmatism out. Whichever are on are refined together. There "
            "is no learning rate or iteration count to set.\n\n"
            "Writes particles.cs or particles.star, the input with only the refined CTF columns "
            "changed. Reconstruct from it again to get the "
            "improved map; other software can match it to its own particles by uid.",
        )
    )
    group.add_command(
        build_config_command(
            "poses",
            PoseRefinementConfig,
            POSE_REFINEMENT_HELP,
            _REFINE_POSES_GROUPS,
            _poses_callback,
            summary="Refine each particle's rotation and shift against the half maps.",
            help="Takes the particles and the two half maps of a `specter "
            "reconstruct particles` run, and refines every particle's rotation "
            "and in-plane shift, each half against its own map. It is a local "
            "refinement: the poses must already be within a degree or two. There "
            "is no learning rate or iteration count to set.\n\n"
            "Writes particles.cs or particles.star, the input with only alignments3D/pose and "
            "alignments3D/shift changed. Reconstruct from it again to get the "
            "improved map; other software can match it to its own particles by uid.",
        )
    )
    return group
