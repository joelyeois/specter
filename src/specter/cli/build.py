"""`specter build` command group."""

from __future__ import annotations

import rich_click as click

from specter.config import (
    ICE_CACHE_HELP,
    POTENTIAL_HELP,
    TOMOGRAM_HELP,
    IceCacheConfig,
    PotentialConfig,
    TomogramConfig,
)

from ._click_options import (
    CONTEXT_SETTINGS,
    build_config_command,
    load_cli_config,
    prerequisite_usage_error,
)

# (panel title, field names) -- basic-first-advanced-last, same convention as
# cli/simulate.py's _PARTICLE_STACK_GROUPS/_TILT_SERIES_GROUPS. targets/filler/
# membrane/membrane_transmembrane_specs/filaments are all list[dict]-typed
# and skipped entirely by build_config_options (TOML-only) -- not listed
# here, same treatment as that module's own protein_specs/membrane_specs --
# nor is `target_shape` (list[int]), for the same reason.
# "actin" (bool) is the one filaments-related field that IS a real CLI flag.
_TOMOGRAM_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Specimen",
        [
            "voxel_size",
            "filler_occupancy_fraction",
            "packing_gap",
            "max_tilt_angle",
            "tilt_axis",
        ],
    ),
    (
        "Filler tables",
        [
            "filler_from_pei2016",
            "filler_pei2016_abundance_weighting",
            "filler_from_cryoetsim",
            "filler_table_max_mw_kda",
            "filler_table_min_mw_kda",
            "filler_table_exclude",
        ],
    ),
    (
        "Membrane",
        [
            "membrane_region_density_threshold",
            "membrane_region_max_passes",
            "membrane_min_transmembrane_spacing",
        ],
    ),
    ("Filaments", ["actin"]),
    (
        "Picks & segmentation",
        ["write_picks", "annotation_version", "write_segmentation"],
    ),
    (
        "Compute",
        [
            "device",
            "accumulator_device",
            "render_workers",
            "render_chunk_size",
            "seed",
        ],
    ),
    # One panel, not two: the tracking flags change what --output_dir means
    # (the leaf the files land in untracked, the root of the numbered job
    # tree tracked -- see pipelines._common.resolve_output_dir), and split
    # across separate panels nothing showed that the two interact.
    (
        "Output & job tracking",
        ["output_dir", "filename", "project", "job_id"],
    ),
    (
        "Advanced",
        [
            "pdb_cache_dir",
            "monomer_library_path",
            "readd_hydrogens",
            "use_deposited_bfactors",
            "scattering_factors",
            "bulk_scattering_factors",
            "packing_voxel_size",
            "bead_roughness",
        ],
    ),
]

_ICE_GROUPS: list[tuple[str, list[str]]] = [
    ("Library", ["n_configs", "n", "dx", "seed_start"]),
    ("Optimisation", ["n_steps", "anneal_hold_steps", "anneal_cool_steps"]),
    ("Compute", ["device"]),
    ("Output", ["output_dir", "overwrite", "diagnostics"]),
]

_POTENTIAL_GROUPS: list[tuple[str, list[str]]] = [
    ("Structure", ["pdb_source", "assembly"]),
    ("Grid", ["voxel_size", "n_pixels"]),
    ("Potential", ["scattering_factors", "use_deposited_bfactors"]),
    ("Compute", ["device"]),
    ("Output & job tracking", ["output_dir", "filename", "project", "job_id"]),
    ("Advanced", ["pdb_cache_dir", "monomer_library_path", "readd_hydrogens"]),
]


def _tomogram_callback(
    config: str | None, n_tomograms: int, **_overrides_raw: object
) -> None:
    """Handle `specter build tomogram`."""
    from specter.pipelines import run_build_tomogram

    cfg = load_cli_config(TomogramConfig, config, exclude={"n_tomograms"})

    # Checked here as well as in run_build_tomogram so a CLI user gets a
    # usage error rather than that function's ValueError as a traceback.
    # Seven of the ten species sources are TOML-only, so this cannot be
    # phrased as "pass --x" the way a single missing field can.
    if not cfg.has_any_species:
        prerequisite_usage_error(
            "A tomogram needs at least one species source, and every one of "
            "them defaults to empty. Quickest runnable start: --config "
            "configs/tomogram.toml. Or with a single flag: "
            "--filler_from_pei2016 True for cytosolic crowding, --actin True "
            "for filaments. Targets, membranes, microtubules, carbon film "
            "and gold beads are set in the TOML only, as [[targets]], "
            "[[membrane]], [[microtubules]], [[carbon_film]] and [[beads]]."
        )

    run_build_tomogram(cfg, n_tomograms=n_tomograms)


def _ice_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter build ice`."""
    from specter.pipelines import run_build_ice_cache

    run_build_ice_cache(load_cli_config(IceCacheConfig, config))


def _potential_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter build potential`."""
    from specter.pipelines import run_build_potential

    run_build_potential(load_cli_config(PotentialConfig, config))


def build_build_group() -> click.RichGroup:
    """Build the `build` command group and its subcommands."""
    group = click.RichGroup(
        name="build",
        help="Build specimen volumes and reusable assets.",
        context_settings=CONTEXT_SETTINGS,
    )
    group.add_command(
        build_config_command(
            "tomogram",
            TomogramConfig,
            TOMOGRAM_HELP,
            _TOMOGRAM_GROUPS,
            _tomogram_callback,
            summary="Build a crowded cellular specimen volume for cryo-ET.",
            help="Combines any of: composited organic membranes (the config's "
            "[[membrane]] entries, each an organelle kind), filaments scattered "
            "through the volume (--actin or [[filaments]]), and densely packed "
            "proteins (the config's [targets] and [filler] tables, gated to "
            "cytosol or lumen when a membrane is present). Membranes are "
            "generated first, then filaments, then the protein fill, each "
            "avoiding what is already placed.\n\n"
            "Saves the volume as .mrc (the --volume_path of `specter simulate "
            "tiltseries`), copick-style .ndjson picks and, by default, "
            "segmentation label volumes (--write_segmentation).",
            extra_params=[
                click.RichOption(
                    ["--n_tomograms"],
                    type=int,
                    default=1,
                    show_default=True,
                    help="Number of independent tomograms to generate. With more "
                    "than one, each is written into its own numbered "
                    "subdirectory of --output_dir (0001/, 0002/, ...), the first "
                    "included, with its own seed derived from --seed and its "
                    "index.",
                    panel="Config",
                )
            ],
        )
    )
    group.add_command(
        build_config_command(
            "ice",
            IceCacheConfig,
            ICE_CACHE_HELP,
            _ICE_GROUPS,
            _ice_callback,
            summary="Generate a library of amorphous-ice configurations.",
            help="An alternative to the library bundled with specter, for "
            "simulations that need ice at another pixel size, in a volume "
            "larger than the bundled cells (256 A at 1 A/voxel), or more "
            "independent configurations. Each one is a full optimisation "
            "against the S(k) and ML-BOP energy of real amorphous ice, costing "
            "about 2.5 minutes on one GPU at the default cell size. Pass "
            "several GPUs to --device to shard them, and re-run the same "
            "command to resume an interrupted run.\n\n"
            "Point a simulation's --ice_cache_dir at the output directory to "
            "use the result.",
        )
    )
    group.add_command(
        build_config_command(
            "potential",
            PotentialConfig,
            POTENTIAL_HELP,
            _POTENTIAL_GROUPS,
            _potential_callback,
            summary="Render the electrostatic potential of one atomic model.",
            help="Takes an accession code or a local .cif/.pdb (--pdb_source) "
            "and saves the potential as .mrc, in volts, with the voxel size in "
            "the header: the model alone, in vacuum, centred in a cubic box "
            "that is sized from the structure unless --n_pixels is given. Use "
            "it as a reference map, a template or an initial model.",
        )
    )
    return group
