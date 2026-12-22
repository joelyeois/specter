"""`specter refine` command group."""

from __future__ import annotations

import rich_click as click

from specter.config import CTF_REFINEMENT_HELP, CTFRefinementConfig

from ._click_options import CONTEXT_SETTINGS, build_config_command, load_cli_config

# (panel title, field names) for `specter refine ctf`, basic first.
_REFINE_CTF_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Data",
        [
            "cs_path",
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
    ("Compute", ["device"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Advanced", ["scattering_model", "ews_curvature_sign"]),
]


def _ctf_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter refine ctf`."""
    from specter.pipelines import run_ctf_refinement

    run_ctf_refinement(load_cli_config(CTFRefinementConfig, config))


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
            summary="Refine each micrograph's astigmatism against the half maps.",
            help="Takes the particles and the two half maps of a `specter "
            "reconstruct particles` run, and refines one astigmatism correction "
            "per micrograph, each half against its own map. There is no learning "
            "rate or iteration count to set.\n\n"
            "Writes particles.cs, the input with only the defocus values and "
            "astigmatism angle changed. Reconstruct from it again to get the "
            "improved map; other software can match it to its own particles by uid.",
        )
    )
    return group
