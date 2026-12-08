"""`specter refine` -- refine imaging parameters against a finished reconstruction."""

from __future__ import annotations

import rich_click as click

from ._click_options import CONTEXT_SETTINGS


def build_refine_group() -> click.RichGroup:
    """Build the `specter refine` command group."""

    @click.group(name="refine", context_settings=CONTEXT_SETTINGS)
    def refine() -> None:
        """Refine imaging parameters against a finished reconstruction.

        Each command holds the reconstruction's half maps fixed, fits each
        gold-standard half's particles against that half's own map, and
        writes the result as a new job beside the reconstruction.
        """

    @refine.command(name="ctf", context_settings=CONTEXT_SETTINGS)
    @click.option(
        "--job",
        "job_dir",
        required=True,
        type=click.Path(exists=True, file_okay=False),
        help="Run directory of a finished gold-standard reconstruction (.../J00N).",
    )
    @click.option(
        "--params",
        "components",
        default="defocus,astig",
        show_default=True,
        help="Comma-separated components to refine: defocus (mean defocus), "
        "astig (both astigmatism components), cs (spherical aberration, fitted "
        "first, globally, together with a global defocus).",
    )
    @click.option(
        "--per",
        type=click.Choice(["micrograph", "exposure_group", "global"]),
        default="micrograph",
        show_default=True,
        help="One correction per micrograph (location/micrograph_uid, else "
        "location/micrograph_path, else motion/path), per exposure group, or "
        "for the whole set.",
    )
    @click.option(
        "--group-field",
        default=None,
        help="A .cs field to group by instead of --per's choice, e.g. motion/path.",
    )
    @click.option(
        "--step",
        type=float,
        default=None,
        help="Design step in Angstrom. Default: a 0.5 rad phase change at the "
        "map's resolution.",
    )
    @click.option(
        "--resolution",
        type=float,
        default=None,
        help="High-resolution end of the fitted band (Angstrom). Default: the "
        "job's gold-standard resolution.",
    )
    @click.option(
        "--low-resolution",
        type=float,
        default=20.0,
        show_default=True,
        help="Low-resolution end of the fitted band (Angstrom).",
    )
    @click.option(
        "--holdout",
        type=click.FloatRange(0.01, 0.5),
        default=0.1,
        show_default=True,
        help="Fraction of each half kept out of the fit for the held-out test.",
    )
    @click.option(
        "--max-particles",
        type=click.IntRange(min=1),
        default=None,
        help="Most particles per half used in the fit. Default: all but the held-out fraction.",
    )
    @click.option(
        "--min-particles",
        type=click.IntRange(min=1),
        default=10,
        show_default=True,
        help="Smallest group fitted; smaller groups keep their input CTF.",
    )
    @click.option(
        "--rounds",
        type=click.IntRange(min=1),
        default=2,
        show_default=True,
        help="Fitting rounds, each centred on the previous estimate.",
    )
    @click.option(
        "--batch",
        type=click.IntRange(min=1),
        default=16,
        show_default=True,
        help="Particles per forward pass.",
    )
    @click.option("--device", default="cuda:0", show_default=True, help="Torch device.")
    @click.option(
        "--force",
        is_flag=True,
        help="Write the refined CTF even if held-out particles are not predicted better.",
    )
    def ctf(
        job_dir: str,
        components: str,
        per: str,
        group_field: str | None,
        step: float | None,
        resolution: float | None,
        low_resolution: float,
        holdout: float,
        max_particles: int | None,
        min_particles: int,
        rounds: int,
        batch: int,
        device: str,
        force: bool,
    ) -> None:
        """Refine Cs, mean defocus and astigmatism.

        Writes particles_ctf.cs (the input .cs with only ctf/df1_A,
        ctf/df2_A, ctf/df_angle_rad and, with cs, ctf/cs_mm changed,
        readable by CryoSPARC) and
        ctf_refine.json into a new job. The refined values are written only
        if held-out particles, scored against the other half's map, are
        predicted better; otherwise the input CTF is written unchanged.
        Reconstruct from it with --cs_file.
        """
        from specter.pipelines import run_ctf_refinement

        run_ctf_refinement(
            job_dir,
            components=tuple(c.strip() for c in components.split(",") if c.strip()),
            per=per,  # type: ignore[arg-type]
            group_field=group_field,
            step=step,
            low_resolution=low_resolution,
            resolution=resolution,
            holdout=holdout,
            max_particles=max_particles,
            min_particles=min_particles,
            rounds=rounds,
            batch=batch,
            device=device,
            force=force,
        )

    return refine
