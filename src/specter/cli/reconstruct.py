"""`specter reconstruct` command group."""

from __future__ import annotations

import rich_click as click

from specter.config import (
    RECONSTRUCTION_HELP,
    TOMOGRAM_RECONSTRUCTION_HELP,
    ReconstructionConfig,
    TomogramReconstructionConfig,
)

from ._click_options import CONTEXT_SETTINGS, build_config_command, load_cli_config

# (panel title, field names) -- basic-first-advanced-last, the same convention
# as cli/simulate.py's _PARTICLE_STACK_GROUPS and cli/build.py's
# _TOMOGRAM_GROUPS.
_RECONSTRUCT_PARTICLE_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Data",
        [
            "cs_path",
            "images_path",
            "address_by_blob_idx",
            "dose",
            "image_units",
            "halfset",
            "n_particles",
        ],
    ),
    (
        "Optimisation",
        [
            "epochs",
            "batchsize",
            "solver",
            "solver_iterations",
            "solver_batchsize",
            "lr",
            "scheduler",
            "lr_decay",
            "init_volume",
            "init_lowpass",
        ],
    ),
    ("Symmetry", ["symmetry", "symmetry_mode", "symmetry_batchsize"]),
    ("Sanity check", ["test_run", "bin_factor"]),
    ("Compute", ["device", "precision", "micro_batchsize", "num_workers"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Reference maps", ["fsc_ref", "fsc_mask", "cryosparc_ref"]),
    (
        "Refinement",
        [
            "lr_R",
            "lr_T",
            "lr_D",
            "defocus_offset",
            "ctf_groups",
            "lr_A",
            "lr_M",
            "lr_Cs",
            "prior_astigmatism",
            "prior_defocus",
        ],
    ),
    (
        "Advanced",
        [
            "scattering_model",
            "ews_curvature_sign",
            "alpha",
            "bfactor",
            "rotate_mode",
        ],
    ),
]


_RECONSTRUCT_TOMOGRAM_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Data",
        [
            "tilt_series_path",
            "aln_path",
            "ctf_path",
            "pixel_size",
            "image_units",
            "dose_per_tilt",
            "voltage",
            "cs",
            "defocus_hand",
        ],
    ),
    ("Volume", ["voxel_size", "thickness", "extend"]),
    ("Prior and solver", ["smoothness", "tv_weight", "tv_delta", "iterations"]),
    ("Large volumes", ["strips", "max_voxels"]),
    ("Sanity check", ["test_run", "bin_factor"]),
    ("Compute", ["device", "tilt_batch"]),
    ("Output & job tracking", ["output_dir", "project", "job_id"]),
    ("Advanced", ["scattering_model", "alpha", "flat_field"]),
]


def _particle_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter reconstruct particles`."""
    from specter.pipelines import run_reconstruction

    run_reconstruction(load_cli_config(ReconstructionConfig, config))


def _tomogram_callback(config: str | None, **_overrides_raw: object) -> None:
    """Handle `specter reconstruct tomogram`."""
    from specter.pipelines import run_tomogram_reconstruction

    run_tomogram_reconstruction(load_cli_config(TomogramReconstructionConfig, config))


def build_reconstruct_group(name: str = "reconstruct") -> click.RichGroup:
    """
    Build the `reconstruct` command group and its subcommands.

    Parameters
    ----------
    name : str
        Name to register the group under. `cli/_cli.py` builds it twice, as
        `reconstruct` and as `ghostbuster`, so the solver is reachable under
        the name the docs and the Python API call it by. A second group
        object rather than the same one registered twice: click derives a
        command's own `name` at construction, and sharing one instance across
        two keys would have `--help` print whichever name was registered
        first, whatever the user actually typed.

        A separate `ghostbuster` console script would have been the other way
        to do this, and is deliberately not: the name is already taken on
        PyPI by an unrelated AWS tool whose package installs a `ghostbuster`
        entry point, so both would write the same file into a shared
        environment and the later install would silently win.

    Returns
    -------
    click.RichGroup
        The group, with its subcommands attached.
    """
    group = click.RichGroup(
        name=name,
        help="Reconstruct 3D volumes from experimental images.",
        context_settings=CONTEXT_SETTINGS,
    )
    # `particles`, as in `specter simulate particles` and `specter match
    # particles`. The command was first released as `particle`, which stays
    # as a hidden second name.
    for command_name in ("particles", "particle"):
        group.add_command(
            build_config_command(
                command_name,
                ReconstructionConfig,
                RECONSTRUCTION_HELP,
                _RECONSTRUCT_PARTICLE_GROUPS,
                _particle_callback,
                summary="Reconstruct a 3D volume from a single-particle stack.",
                help="Fits the physics-based forward model that `specter "
                "simulate particles` generates with. Takes a CryoSPARC .cs file "
                "for the poses and CTF parameters (--cs_path) plus the "
                ".mrc/.mrcs stack it indexes (--images_path), and writes the "
                "reconstructed volume, per-epoch volumes and FSC curves into a "
                "numbered run directory.\n\n"
                "Start with --test_run, which fits one epoch on binned images "
                "and exercises every path and parameter for a fraction of the "
                "cost. Pose, translation and defocus refinement (--lr_R, "
                "--lr_T, --lr_D) are validated against ground truth with the "
                "map held fixed, not alongside map refinement.",
                hidden=command_name == "particle",
            )
        )
    group.add_command(
        build_config_command(
            "tomogram",
            TomogramReconstructionConfig,
            TOMOGRAM_RECONSTRUCTION_HELP,
            _RECONSTRUCT_TOMOGRAM_GROUPS,
            _tomogram_callback,
            summary="Reconstruct a tomogram from an AreTomo3-aligned tilt series.",
            help="Fits the physics-based forward model that `specter simulate "
            "tiltseries` generates with. Takes the tilt series, its .aln "
            "alignment and its per-tilt CTF file; the poses and defocus are "
            "held fixed. Writes the part of the volume under the images, with "
            "the tilt axis turned onto x, into a numbered run directory.\n\n"
            "Choose the prior's weight per dataset, and start with --test_run.",
        )
    )
    return group
