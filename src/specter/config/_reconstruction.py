"""ReconstructionConfig: parameters for single-particle reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

from ._common_fields import (
    job_id_setting,
)
from .._defaults import LR_DECAY, SCHEDULER
from ._field import help_of, setting
from typing import ClassVar, Literal
from specter.options import (
    EwaldSphereSign,
    ImageUnits,
    PoseMode,
    Scheduler,
    SymmetryMode,
)


@dataclass
class ReconstructionConfig:
    """Parameters for single-particle reconstruction, loaded from a TOML config file.

    Drives `specter.pipelines.run_reconstruction` (the `specter reconstruct
    particles` command), which builds a `specter.ghostbuster.Ghostbuster` from
    these fields and fits it. Every field maps one-to-one onto a `Ghostbuster`
    constructor argument, except the output/job fields, which decide where the
    run writes, and `test_run`/`bin_factor`, which pick `test_run()` over
    `run()`.

    One of `Ghostbuster`'s arguments has no field here: `lpp_params`, a nested
    table of laser-phase-plate settings, has no spelling a config field or a
    CLI flag can carry, so it remains Python-API-only.
    """

    #: Keys and flags this config was first released with, still accepted.
    DEPRECATED_ALIASES: ClassVar[dict[str, str]] = {
        "cs_file": "cs_path",
        "mrc_file": "images_path",
        "dose_per_angstrom": "dose",
    }

    # --- Data ---
    # The CryoSPARC .cs file supplying poses, CTF parameters and per-particle
    # scale, and the particle stack it indexes into. No .star equivalent yet:
    # Ghostbuster reads .cs only (io/_relion.py's reader is not wired in).
    cs_path: str = setting(
        help=(
            "CryoSPARC .cs file holding the particle poses, CTF "
            "parameters and per-particle scale."
        ),
        check="existing_file",
    )
    # The particle stack, paired with the .cs file by row: row i of the .cs is
    # slice i of this stack. Checked against blob/idx rather than assumed -- a
    # CryoSPARC restack does not write its stack in row order, and reading one as
    # if it did pairs every pose with another particle's image, silently.
    images_path: str = setting(
        help=(
            "Particle stack (.mrc/.mrcs) in the .cs file's row order: row i of "
            "the .cs is slice i of the stack. Refused when the .cs file's own "
            "blob/idx says otherwise."
        ),
        check="existing_file",
    )
    # Total fluence per image, e-/A^2. Sets the Poisson statistics the loss is
    # weighted by, so it has to be the real value for the dataset.
    dose: float = setting(
        help=(
            "Total fluence per image in e-/Angstrom^2. Sets the "
            "Poisson statistics the loss is weighted by, so it must be the dataset's "
            "real value."
        ),
        check="positive",
    )
    # What the stack's values are. A CryoSPARC/RELION stack is normalised; each
    # image is brought to the recorded polarity by its blob/sign (-1 when the
    # .cs does not record one) and mapped back to counts from the dose. A stack
    # already in electron counts is used as it is.
    image_units: ImageUnits = setting(
        "normalized",
        help=(
            "What images_path's values are: 'normalized' (a CryoSPARC/RELION stack, "
            "mapped back to counts from dose) or 'counts' (electrons "
            "per pixel, used as is)."
        ),
    )
    # Read a stack that is NOT in row order where the .cs file says the images
    # are. The escape hatch for pointing straight at a CryoSPARC restack without
    # exporting a row-ordered copy of it first.
    address_by_blob_idx: bool = setting(
        False,
        help=(
            "Read images_path at the .cs file's blob/idx instead of by row, for a "
            "stack that is not in row order (a CryoSPARC restack). Otherwise such "
            "a stack is refused rather than read wrong."
        ),
    )
    # Which gold-standard half-set to reconstruct. "gold" (the default)
    # reconstructs A and B and computes the halfmap FSC between them; "A"/"B"
    # select a single halfset (and name the outputs volume_A.mrc / volume_B.mrc),
    # useful for a quick test of one half; "all" uses every particle in one
    # single-volume run, ignoring the split entirely.
    halfset: Literal["A", "B", "all", "gold"] = setting(
        "gold",
        help=(
            "Which gold-standard half-set to reconstruct. gold (the "
            "default) reconstructs A and B and computes the halfmap FSC between "
            "them; A or B alone reconstructs just that half, e.g. for a quick test; "
            "all uses every particle in one single-volume run, ignoring the split."
        ),
    )
    # Reconstruct only the first N particles. Useful for a quick run before
    # committing to the full stack; None uses all of them.
    n_particles: int | None = setting(
        None,
        help="Reconstruct only the first N particles instead of the whole stack.",
        check="positive",
    )

    # --- Optimisation ---
    epochs: int = setting(
        5, help="Number of passes over the particle stack.", check="positive"
    )
    # The global batch: several devices split each batch between them and
    # take the one-device step (see `ghostbuster._training`).
    batchsize: int = setting(
        3,
        help=(
            "Particles per optimisation step, over every device: several "
            "devices split each batch between them."
        ),
        check="positive",
    )
    # What follows the Adam epochs in a gold run. "converged" minimises the
    # same loss plus a Wiener prior built from the Adam halves' FSC, by
    # preconditioned conjugate gradients over every particle, and writes the
    # unfiltered (volume_<h>.mrc) and filtered (volume_<h>_filtered.mrc)
    # minimiser; the Adam maps stay as volume_<h>_adam.mrc. Four iterations
    # from five Adam epochs matched a sixteen-iteration solve to 1 - FSC
    # <= 3e-6 (EMPIAR-13202, 100 kV).
    solver: Literal["converged", "adam"] = setting(
        "converged",
        help=(
            "converged (the default): after the Adam epochs, solve each half "
            "to the minimum of the image loss plus a Wiener prior from the "
            "Adam half-maps' FSC. adam: keep the Adam maps. Gold runs only."
        ),
    )
    solver_iterations: int = setting(
        4,
        help="Conjugate-gradient iterations of the converged solve, per half.",
        check="positive",
    )
    # Particles per forward pass of the converged solve; the solution does not
    # depend on it. "auto" predicts the largest batch that fits in device
    # memory from probes of a few small batches, before the first pass:
    # cuFINUFFT allocates outside PyTorch, and a failed allocation there
    # leaves the CUDA context unusable, so the batch cannot be found by
    # halving after an out-of-memory error. Config-only, as the CLI flag
    # takes an integer.
    solver_batchsize: int | Literal["auto"] = setting(
        "auto",
        help=(
            "Particles per forward pass of the converged solve. 'auto' (the "
            "default) predicts the largest batch that fits in "
            "device memory; an integer fixes it. The solution does not depend "
            "on it."
        ),
        check="positive",
    )
    # Volume learning rate. None freezes the volume, which is what refining
    # poses alone means.
    lr: float | None = setting(
        0.1,
        help=(
            "Learning rate for the volume. Unset (None) freezes the volume, "
            "which is what refining poses alone means."
        ),
        check="non_negative",
    )
    scheduler: Scheduler = setting(
        SCHEDULER, help="Learning-rate schedule for the volume optimiser."
    )
    lr_decay: float = setting(
        LR_DECAY,
        help=(
            "Decay rate for the LambdaLR schedule: multiplier = "
            "1 / (1 + lr_decay * sqrt(global_step)). Unused by other schedulers."
        ),
        check="non_negative",
    )
    # Unset starts from zeros. A strongly scattering specimen (a peak phase of
    # several radians) can leave the optimiser on a wrapped-phase solution
    # from zeros that a low-resolution start avoids.
    init_volume: str | None = setting(
        None,
        help=(
            "Starting volume (.mrc) instead of zeros, on the reconstruction's grid "
            "or an integer multiple of it (block-averaged down, as --test_run "
            "needs). Both gold-standard halves start from it, so low-pass it "
            "with --init_lowpass to keep the halves independent."
        ),
        check="existing_file",
    )
    init_lowpass: float | None = setting(
        None,
        help=(
            "Low-pass --init_volume to this resolution (Angstrom) before starting. "
            "Unset uses it as it is."
        ),
        check="positive",
    )

    # --- Symmetry ---
    symmetry: str | None = setting(
        None,
        help=(
            "Point-group symmetry enforced on the volume, e.g. C3, D7, I1. Omit for C1."
        ),
    )
    symmetry_mode: SymmetryMode = setting(
        "exact",
        help=(
            "How the point group is averaged. exact: through the volume's own "
            "transform at rotated frequencies, with no interpolation. real/fourier: "
            "by interpolated rotation, which attenuates the map every epoch."
        ),
    )
    symmetry_batchsize: int | None = setting(
        None,
        help=(
            "Batch size used when applying symmetry operators to the volume with "
            "symmetry_mode real or fourier. Lower it if symmetry expansion runs "
            "out of memory. exact does not use it."
        ),
        check="positive",
    )

    # --- Sanity check ---
    # Run one epoch on bin_factor-binned images and stop, instead of the full
    # fit. Every file path, .cs field and physics setting is exercised, at a
    # fraction of the cost -- run this before a multi-hour job.
    test_run: bool = setting(
        False,
        help=(
            "Run one epoch on binned images and stop, instead of the "
            "full fit. Exercises every path, .cs field and physics setting at a "
            "fraction of the cost. Run it before a multi-hour job."
        ),
    )
    bin_factor: int = setting(
        8, help="Spatial binning factor used by --test_run.", check="positive"
    )

    # --- Compute ---
    # "cpu" | "cuda" | "cuda:N" | a bare GPU index | a comma-separated list of
    # GPU indices ("0,1"), which trains data-parallel across them. A gold run
    # first divides the list between its halves (A every other device from
    # the first, B the rest), each half data-parallel across its share.
    device: str = setting(
        "cuda",
        help=(
            "cpu | cuda | cuda:N | a bare GPU index | a comma-separated "
            "list of GPU indices (0,1), which trains and solves data-parallel "
            "across them, one process each. A gold run divides the list "
            "between its halves: A takes every other device from the first, "
            "B the rest."
        ),
    )
    precision: str = setting(
        "16-mixed",
        help="Training precision: 16-mixed, bf16-mixed or 32. Forced to 32 on CPU.",
    )
    # Gradient accumulation: the batch's particles go through the forward and
    # backward this many at a time and the optimisers step once, which is the
    # unsplit update to float rounding. Memory, not speed: a multislice
    # gradient at a 300 box needs ~2 GB per particle. "auto" (the default)
    # predicts the chunk from probes of a few small chunks on the first step,
    # and halves on a PyTorch out-of-memory error; on the CPU it is the batch.
    micro_batchsize: int | Literal["auto"] | None = setting(
        "auto",
        help=(
            "Run each batch through the forward and backward this many "
            "particles at a time, accumulating the gradient, and step once: "
            "the same update in less device memory. 'auto' (the default) "
            "predicts the largest chunk that fits in device memory; an "
            "integer fixes it."
        ),
        check="positive",
    )
    num_workers: int = setting(
        0,
        help="Dataloader worker processes; 0 avoids multiprocessing for resident images.",
        check="non_negative",
    )

    # --- Output & job tracking ---
    # Every run is numbered and routed through `specter.jobs`: the directory
    # becomes output_dir/[project/]reconstructions/<job_id>/, numbered
    # J001, J002, ... (shared across every job type in the project, not just
    # reconstructions), with a job.json recording the full parameter set,
    # git commit and status. That is what makes two halfset runs (halfset
    # "A" then "B") shareable into one job directory, and what lets a batch
    # script pin a job_id up front and resume into it.
    #
    # `project` is optional, not required: leaving it unset doesn't mean
    # "untracked" -- it drops just the project-name segment
    # (output_dir/reconstructions/<job_id>/), the implicit default project
    # for whatever output_dir resolves to. Pass `--project` to split one
    # output_dir into several named projects, e.g. one shared scratch
    # directory used across unrelated structures.
    project: str | None = setting(
        None,
        help=(
            "Name for a group of jobs, e.g. one structure's worth of "
            "runs. Optional. Every run is numbered and gets a job.json "
            "regardless; omitting it drops only the project-name segment and "
            "uses output_dir's implicit default project instead of a named one. "
            "Pass this to split one output_dir into "
            "several, e.g. one shared scratch directory used across structures."
        ),
    )
    job_id: str | None = job_id_setting(
        "This is how two halfset runs share one job.",
    )
    # Defaults to the project root discovered by walking up from cwd looking
    # for an existing .specter marker (find_specter_project_root()), the
    # same way `git` resolves the nearest ancestor containing .git -- so
    # running from a subdirectory of an already-initialised project still
    # lands in the same project, rather than starting a second,
    # disconnected job tree (and job numbering restarting from J001) right
    # where you happened to be standing.
    output_dir: str | None = setting(
        None,
        help=(
            "The one directory this run writes under. Every reconstruction is tracked, so this is always the root of the numbered "
            "job tree ([<project>/]reconstructions/J00N/), never the leaf the "
            "files land in directly. Defaults to the project root found by "
            "walking up from cwd looking for an existing .specter marker, the same "
            "way git finds the nearest .git, so running from a subdirectory of "
            "an already-initialised project lands in the same project."
        ),
    )

    # --- Reference maps (FSC logging only, never optimised against) ---
    fsc_ref: str | None = setting(
        None,
        help=(
            "Reference volume (.mrc) for map-to-model FSC logging. It is used "
            "for reporting only and never optimised against."
        ),
        check="existing_file",
    )
    fsc_mask: str | None = setting(
        None,
        help="Mask volume (.mrc) applied before the FSC is computed.",
        check="existing_file",
    )
    # One path, used for whichever halfset runs, or a comma-separated
    # "<A>,<B>" pair naming one reference per halfset. The pair is what a
    # halfset="gold" run wants: it reconstructs both halves, and each should
    # be compared against CryoSPARC's matching half-map rather than both
    # against the same one. See `cryosparc_ref_for_halfset`.
    cryosparc_ref: str | None = setting(
        None,
        help=(
            "CryoSPARC's own reconstruction (.mrc), plotted "
            "alongside --fsc_ref for comparison. Only used when --fsc_ref is given "
            "too. Accepts a comma-separated '<A>,<B>' pair to compare each halfset "
            "against CryoSPARC's matching half-map, which is what --halfset gold "
            "wants; a single path is used for whichever halfset runs."
        ),
    )

    # --- Refinement ---
    # Pose and defocus refinement. Validated against ground truth with the map
    # held fixed (tests/test_reconstructor_refinement.py): each group, and all
    # three together, recover their truth from a few degrees, Angstrom and
    # hundred Angstrom of error. Not validated alongside map refinement.
    lr_R: float | None = setting(
        None,
        help=(
            "Learning rate for per-particle rotations. Validated against ground "
            "truth with the map held fixed (no --lr): a few degrees of error "
            "converge to the noise-limited optimum. Not validated alongside map "
            "refinement."
        ),
        check="non_negative",
    )
    lr_T: float | None = setting(
        None,
        help="Learning rate for per-particle translations. Validated as --lr_R is.",
        check="non_negative",
    )
    lr_D: float | None = setting(
        None,
        help=(
            "Learning rate for the defocus offset every particle shares. "
            "Validated as --lr_R is."
        ),
        check="non_negative",
    )
    # Constant offset in Angstrom added to every particle's dfu/dfv before the
    # transfer function is built. The starting point for lr_D refinement.
    defocus_offset: float = setting(
        0.0,
        help=(
            "Constant offset in Angstrom added to every particle's "
            "dfu/dfv. The starting point when --lr_D refinement is enabled."
        ),
    )
    # Per-group (micrograph or exposure group) astigmatism and mean defocus,
    # and one Cs offset, stepped by Adam. On EMPIAR-13202 100 kV, Newton steps
    # on the same parameters with the map held fixed reproduced a grid search
    # for astigmatism, but not for Cs, which the map absorbs. Adam alongside
    # the map gave noisier astigmatism and a worse map (user guide, Limitations).
    ctf_groups: Literal["micrograph", "exposure_group"] | None = setting(
        None,
        help=(
            "What shares one refined astigmatism and mean-defocus correction: "
            "micrograph (location/micrograph_uid, else motion/path) or "
            "exposure_group (ctf/exp_group_id). Required by --lr_A and --lr_M."
        ),
    )
    lr_A: float | None = setting(
        None,
        help=(
            "Learning rate in Angstrom for each CTF group's astigmatism "
            "correction: two components, along each particle's astigmatism "
            "axis and at 45 degrees to it. Experimental: refined alongside the "
            "map (--lr), the corrections were noisy and the map worse than with "
            "the map held fixed."
        ),
        check="non_negative",
    )
    lr_M: float | None = setting(
        None,
        help=(
            "Learning rate in Angstrom for each CTF group's mean-defocus "
            "correction. Experimental, as --lr_A is."
        ),
        check="non_negative",
    )
    lr_Cs: float | None = setting(
        None,
        help=(
            "Learning rate in mm for a spherical-aberration offset all particles "
            "share. Experimental: with the map held fixed the offset is "
            "underestimated, since the map absorbs most of it."
        ),
        check="non_negative",
    )
    prior_astigmatism: float | None = setting(
        None,
        help=(
            "Standard deviation in Angstrom of a zero-mean Gaussian prior on each "
            "group's astigmatism correction, which shrinks a group of few "
            "particles towards no correction. None: no prior."
        ),
        check="positive",
    )
    prior_defocus: float | None = setting(
        None,
        help="The same prior, in Angstrom, on each group's mean-defocus correction.",
        check="positive",
    )

    # --- Forward model ---
    # Defaults to rytov rather than the simulator's multislice: reconstruction
    # runs the forward model once per particle per step, and rytov is the
    # cheapest model that still carries curvature of the Ewald sphere.
    scattering_model: Literal[
        "multislice", "rytov", "firstborn", "projection", "ctf"
    ] = setting(
        "rytov",
        help=(
            "Wave propagation model used by the forward pass. "
            "rytov is the default here rather than multislice: the model runs once "
            "per particle per step, and rytov is the cheapest one that still carries "
            "Ewald-sphere curvature. ctf is the linear weak-phase model on a flat "
            "Ewald sphere, the forward model of a reconstruction without Ewald correction."
        ),
    )
    ews_curvature_sign: EwaldSphereSign = setting(
        "negative",
        help=(
            "Sign of the Ewald-sphere curvature. The correct sign follows from the "
            "instrument's image geometry, not from a software convention, so try "
            "both on a new dataset: the wrong one costs resolution wherever the "
            "curvature matters."
        ),
    )
    # Unset reads the amplitude contrast from the .cs file, which is where it
    # belongs as data. Setting it is for experiments on the forward model
    # itself, an alpha sweep say, without rewriting the .cs file.
    alpha: float | None = setting(
        None,
        help=(
            "Amplitude contrast ratio for the forward model, overriding the "
            ".cs file's ctf/amp_contrast. Unset uses the .cs file's value."
        ),
        range=(0.0, 1.0),
    )
    bfactor: float | None = setting(
        None,
        help=(
            "Isotropic B-factor envelope in Angstrom^2 damping "
            "high-resolution signal in the forward model."
        ),
        check="non_negative",
    )
    # Unset pairs the mode with scattering_model (Propagation.rotation):
    # surface for the single-scatter models, exact for multislice. Both
    # carry pose gradients, so lr_R and lr_T keep the pairing.
    rotate_mode: PoseMode | None = setting(
        None,
        help=(
            "How each particle's pose is applied. Unset (the default) pairs it "
            "with scattering_model: surface for projection, firstborn, rytov and "
            "ctf, exact for multislice; both refine rotations and "
            "shifts. surface: sample the unrotated volume's transform on the "
            "posed Ewald surface (single-scatter models only). exact: rotate it "
            "through its transform at rotated frequencies. real/fourier: "
            "trilinear interpolation."
        ),
    )


RECONSTRUCTION_HELP: dict[str, str] = help_of(ReconstructionConfig)


def parse_cryosparc_ref(cryosparc_ref: str | None) -> list[str]:
    """
    Split a ``cryosparc_ref`` into its component paths.

    Parameters
    ----------
    cryosparc_ref : str or None
        One path, or a comma-separated ``"<A>,<B>"`` pair of them.

    Returns
    -------
    list of str
        Empty when nothing was given, otherwise the comma-separated parts
        with surrounding whitespace stripped. The shape is not validated
        here -- `specter.config.validate_config` rejects anything that is
        not one or two non-empty paths.
    """
    if cryosparc_ref is None:
        return []
    return [part.strip() for part in str(cryosparc_ref).split(",")]


def cryosparc_ref_for_halfset(cryosparc_ref: str | None, halfset: str) -> str | None:
    """
    The CryoSPARC reference a single halfset reconstruction should use.

    A ``halfset="gold"`` run reconstructs both halves from one config, so the
    pair form is the only way to give each half its own reference -- without
    it both halves would be plotted against CryoSPARC's half-map A, which
    silently mislabels the overlay on half B's FSC figure.

    Parameters
    ----------
    cryosparc_ref : str or None
        One path, used for whichever halfset runs, or a comma-separated
        ``"<A>,<B>"`` pair naming one reference per halfset.
    halfset : str
        The halfset being reconstructed, as spelled by
        `ReconstructionConfig.halfset`.

    Returns
    -------
    str or None
        The reference for ``halfset``, or None if none was given.
    """
    refs = parse_cryosparc_ref(cryosparc_ref)
    if not refs:
        return None
    return refs[1] if halfset == "B" and len(refs) == 2 else refs[0]
