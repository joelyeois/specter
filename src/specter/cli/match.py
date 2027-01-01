"""`specter match` command group."""

from __future__ import annotations

import rich_click as click

from specter.config import (
    MATCH_HELP,
    TILT_SERIES_MATCH_HELP,
    MatchConfig,
    TiltSeriesMatchConfig,
)

from ._click_options import CONTEXT_SETTINGS, build_config_command, load_cli_config

# (panel title, field names) for `specter match particles`, basic first.
# What a run is about (the refinement, its images, the structure), then the
# acquisition card no file carries, then how much to probe, then output.
_MATCH_PARTICLE_GROUPS: list[tuple[str, list[str]]] = [
    ("Inputs", ["metadata_path", "images_path", "pdb_source", "assembly"]),
    (
        "Acquisition",
        ["detector_model", "dose", "dose_rate", "energy_filter", "cc", "energy_spread"],
    ),
    (
        "Absorption",
        [
            "absorption_model",
            "inelastic_mfp_solvent",
            "inelastic_mfp_specimen",
            "dose_weights_path",
            "dose_weights_max_frequency",
        ],
    ),
    ("Probing", ["n_probe", "n_battery", "probe_bin", "write_stack"]),
    ("Compute", ["device", "probe_workers", "seed"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Advanced", ["pdb_cache_dir", "monomer_library_path", "n_frames"]),
]


# What was recorded, what no file says about it, what to simulate, then output.
_MATCH_TILT_SERIES_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Inputs",
        ["stack_path", "mdoc_path", "tilt_path", "tomogram_path", "defocus_path"],
    ),
    (
        "Acquisition",
        [
            "detector_model",
            "defocus",
            "phase_shift_rad",
            "voltage",
            "pixel_size",
            "counts_per_electron",
        ],
    ),
    (
        "Specimen",
        [
            "targets",
            "target_copies",
            "thickness",
            "tomogram_voxel_size",
            "inelastic_mfp_specimen",
            "measure_crowding",
        ],
    ),
    ("Simulation", ["voxel_size", "field_size", "n_tomograms"]),
    ("Compute", ["device", "seed"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
]


def _tiltseries_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter match tiltseries`."""
    from specter.pipelines import run_match_tilt_dataset, run_match_tiltseries

    cfg = load_cli_config(TiltSeriesMatchConfig, config)
    try:
        if "{name}" in cfg.stack_path:
            run_match_tilt_dataset(cfg)
        else:
            run_match_tiltseries(cfg)
    except ValueError as e:
        raise click.ClickException(str(e)) from e


def _particles_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter match particles`."""
    from specter.pipelines import run_match

    report = run_match(load_cli_config(MatchConfig, config))
    if not report.pose.passed:
        # A shell chain (`specter match ... && specter simulate ...`) must not
        # go on to simulate from the INCOMPLETE matched.toml this run wrote.
        raise click.ClickException(
            "pose-alignment check failed; matched.toml is marked incomplete. "
            + report.warnings[0]
        )


def build_match_group() -> click.RichGroup:
    """Build the `match` command group and its subcommands."""
    group = click.RichGroup(
        name="match",
        help="Derive simulation settings that match an experimental dataset.",
        context_settings=CONTEXT_SETTINGS,
    )
    group.add_command(
        build_config_command(
            "particles",
            MatchConfig,
            MATCH_HELP,
            _MATCH_PARTICLE_GROUPS,
            _particles_callback,
            summary="Derive a simulation config that matches a real particle set.",
            help="Takes a refined particle set (.cs or .star), its images and "
            "the atomic model, and checks that the poses reproduce the "
            "experimental views. Sets the detector, coincidence and damage "
            "terms from the acquisition card, and probes ice thickness and "
            "neighbour spacing against the images.\n\n"
            "Writes a matched.toml for `specter simulate particles`, together "
            "with a report of how close the match is and what, if anything, no "
            "parameter can close.",
        )
    )
    group.add_command(
        build_config_command(
            "tiltseries",
            TiltSeriesMatchConfig,
            TILT_SERIES_MATCH_HELP,
            _MATCH_TILT_SERIES_GROUPS,
            _tiltseries_callback,
            summary="Derive tomogram and tilt-series configs that match a real series.",
            help="Measures a recorded tilt series: the dose each image detected, "
            "from its counts and its noise, the acquisition order and tilt range, "
            "and the specimen's thickness from a reconstruction. Uses no particle "
            "positions, and runs simulations only for --measure_crowding.\n\n"
            "Writes a matched_tomogram.toml for `specter build tomogram` and a "
            "matched_tiltseries.toml for `specter simulate tiltseries`, with a "
            "report of where each value came from and what was not measured.\n\n"
            "With {name} in --stack_path it measures every series of a dataset and "
            "writes --n_tomograms pairs of configs that span them.",
        )
    )
    return group
