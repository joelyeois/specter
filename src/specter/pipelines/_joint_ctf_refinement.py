"""`specter refine ctf` with terms that an exposure group shares."""

from __future__ import annotations

import multiprocessing
import time
import traceback
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from specter.config import CTFRefinementConfig
from specter.devices import parse_device, resolve_available_device
from specter.progress import console, format_elapsed, section

from ._common import resolve_output_dir
from ._ctf_refinement import _receive, _save_agreement

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    import torch

#: Most steps with only a loose prior. They must converge: what is still missing
#: from the aberrations would be missing from the prior's width as well.
_FREE_ITERATIONS = 12
#: Fewest groups, and particles of each half in a group, the prior is measured on.
_MIN_GROUPS, _MIN_PARTICLES = 10, 30


def particle_groups(config: CTFRefinementConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Every row's astigmatism group and exposure group.

    A ``.cs`` file without exposure groups is one group, with a warning. An
    astigmatism group that spans exposure groups is split between them.

    Returns
    -------
    micrograph, exposure : numpy.ndarray
        ``(n,)`` integers, in the file's row order.
    """
    from cryosparc.dataset import Dataset

    from specter.io import particle_ctf_groups

    if "ctf/exp_group_id" in Dataset.load(config.cs_path):
        exposure = particle_ctf_groups(config.cs_path, "exposure_group")
    else:
        exposure = None
    if not config.astigmatism:
        micrograph = exposure
    else:
        try:
            micrograph = particle_ctf_groups(config.cs_path, config.ctf_groups)
        except ValueError as exc:
            raise ValueError(
                f"{exc} --ctf_groups exposure_group shares one astigmatism "
                "correction per exposure group instead, which is coarser."
            ) from exc
    if exposure is None or len(np.unique(exposure)) == 1:
        warnings.warn(
            "The particles are all in one exposure group, so one set of "
            "aberrations is fitted to the whole dataset. If they were recorded at "
            "several beam shifts, assign exposure groups first.",
            stacklevel=3,
        )
    if config.astigmatism and _starts_from_zero(config):
        warnings.warn(
            "The exposure-group terms start from zero, so the half maps are "
            "probably too coarse to refine astigmatism as well. Refine with "
            "--astigmatism false first, reconstruct, then refine all together.",
            stacklevel=3,
        )
    if exposure is None:
        n = len(Dataset.load(config.cs_path))
        exposure = np.zeros(n, dtype=np.int64)
    if micrograph is None:
        micrograph = exposure
    pairs = micrograph * (int(exposure.max()) + 1) + exposure
    return np.unique(pairs, return_inverse=True)[1].reshape(-1), exposure


def _starts_from_zero(config: CTFRefinementConfig) -> bool:
    """Whether the exposure-group terms are unrecorded, or to be ignored."""
    from cryosparc.dataset import Dataset

    dataset = Dataset.load(config.cs_path)
    recorded = {
        "beam_tilt": dataset["ctf/tilt_A"],
        "trefoil": dataset["ctf/trefoil_A"],
        "tetrafoil": dataset["ctf/tetra_A"],
    }
    return config.from_zero or not any(
        recorded[term].any() for term in config.exposure_terms()
    )


def _refine_half(
    config: CTFRefinementConfig,
    half: Literal["A", "B"],
    device: str,
    micrograph: np.ndarray,
    exposure: np.ndarray,
    from_zero: bool,
    pipe: Connection,
) -> None:
    """
    One half's refinement, in a process of its own.

    Sends ``("free", ...)`` after the steps with a loose prior and waits for
    the priors; sends ``("refined", ...)`` and waits for the other half's
    corrections; sends ``("done", ...)`` with how well those explain this
    half's particles. ``("error", traceback)`` if anything fails.
    """
    try:
        import torch
        from cryosparc.dataset import Dataset

        from specter.ghostbuster import Ghostbuster
        from specter.ghostbuster._joint_ctf_refinement import (
            ABERRATIONS,
            JointCTFRefiner,
        )
        from specter.io import extract_parameters_from_csfile
        from specter.settings import Propagation

        # Its own map, so that the halves stay independent. The other half's
        # would fit that half's noise too: on EMPIAR-13202 two rounds of it gave
        # the half maps a correlation of 0.06 in the solvent.
        ghostbuster = Ghostbuster(
            cs_path=config.cs_path,
            images_path=config.images_path,
            dose=config.dose,
            image_units=config.image_units,
            address_by_blob_idx=config.address_by_blob_idx,
            halfset=half,
            n_particles=config.n_particles,
            init_volume=config.map_A if half == "A" else config.map_B,
            propagation=Propagation(
                scattering_model=config.scattering_model,
                ews_curvature_sign=config.ews_curvature_sign,
            ),
        )
        images = ghostbuster._images
        model, _ = ghostbuster._build_reconstructor_and_loader(
            images, ghostbuster._voxel_size, 1
        )
        rows = extract_parameters_from_csfile(
            config.cs_path, halfset=half, n_particles=config.n_particles
        )[8].numpy()
        own_m, compact_m = np.unique(micrograph[rows], return_inverse=True)
        own_e, compact_e = np.unique(exposure[rows], return_inverse=True)
        model._register_astigmatism(
            torch.as_tensor(compact_m.reshape(-1)), None, len(rows)
        )
        recorded_shift = np.asarray(Dataset.load(config.cs_path)["ctf/shift_A"])[rows]
        refiner = JointCTFRefiner(
            model.to(torch.device(device)),
            images,
            torch.as_tensor(compact_e.reshape(-1)),
            config.max_resolution,
            astigmatism=config.astigmatism,
            terms=config.exposure_terms(),
            image_shift=torch.as_tensor(recorded_shift),
        )
        passes: list[dict[str, Any]] = []
        if from_zero:
            refiner.forget_recorded()
            console.print(f"  half {half}  one correction for all, from zero")

            def shown_band(band: float, mean: torch.Tensor) -> None:
                found = " ".join(f"{float(mean[i]):.2f}" for i in refiner.free)
                console.print(f"  half {half}  to {band:g} Å: {found} rad")

            refiner.refine_shared(shown_band)
            shared = refiner.values().mean(0)
            passes.append({ABERRATIONS[i]: float(shared[i]) for i in refiner.free})

        def stage(name: str, **options: Any) -> list[np.ndarray]:
            start, shown = time.time(), [0.0]

            def report(done: float) -> None:
                if done - shown[0] >= 0.25 and done < 1.0:
                    shown[0] = done
                    console.print(f"  half {half}  {name}: {done:.0%}")

            result, found = refiner.refine_groups(report=report, **options)
            seconds = time.time() - start
            console.print(
                f"  half {half}  {name}: {result.iterations:.1f} steps per group, "
                f"last RMS step {result.rms_step:.3f} rad  |  {format_elapsed(seconds)}"
            )
            passes.append({"stage": name, **vars(result), "seconds": seconds})
            return [v.cpu().numpy() for v in vars(found).values()]

        def corrections() -> tuple[np.ndarray, ...]:
            both = refiner.astigmatism_values(), refiner.values()
            return own_m, both[0].cpu().numpy(), own_e, both[1].cpu().numpy()

        found = stage(
            "measuring errors",
            max_iterations=_FREE_ITERATIONS,
            tolerance=0.03,
            fresh=2,
        )
        count = np.bincount(compact_e.reshape(-1))
        unit = float(refiner.unit[0])
        pipe.send(("free", own_m, own_e, *found, count, unit))
        priors = pipe.recv()
        if priors is None:
            return
        stage("refining", astigmatism_prior=priors[0], prior=priors[1], fresh=0)
        pipe.send(("refined", *corrections()))
        other = pipe.recv()
        if other is None:
            return
        astigmatism, known_m = _matched(own_m, other[0], other[1])
        values, known_e = _matched(own_e, other[2], other[3])
        known = known_m[refiner.micrographs.cpu()] & known_e[refiner.groups.cpu()]
        gain = refiner.gain(astigmatism, values, known.to(refiner.offset.device)).cpu()
        ctf = {k: v.numpy() for k, v in model.refined_ctf().items()}
        shift = refiner.shift[refiner.groups].cpu().numpy()
        pipe.send(("done", rows, ctf, shift, gain.numpy(), passes))
    except Exception:  # noqa: BLE001 - reported by the parent, which raises
        pipe.send(("error", traceback.format_exc()))


def _matched(
    own: np.ndarray, other: np.ndarray, values: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """`values` of the groups `other`, in the order of `own`, and which exist."""
    import torch

    _, i, j = np.intersect1d(own, other, return_indices=True)
    out = torch.zeros(len(own), values.shape[1], dtype=torch.float64)
    known = torch.zeros(len(own), dtype=torch.bool)
    out[i], known[i] = torch.as_tensor(values[j]).double(), True
    return out, known


def _write_csfile(config: CTFRefinementConfig, out: Path, halves: list[Any]) -> None:
    """The input file with each half's refined terms in its own rows."""
    from cryosparc.dataset import Dataset

    from specter.io import write_aberrations_to_dataset

    dataset = Dataset.load(config.cs_path)
    for rows, ctf, shift, *_ in halves:
        write_aberrations_to_dataset(dataset, rows, ctf, shift, config.exposure_terms())
        if config.astigmatism:
            dataset["ctf/df1_A"][rows] = ctf["dfu"]
            dataset["ctf/df2_A"][rows] = ctf["dfv"]
            dataset["ctf/df_angle_rad"][rows] = np.deg2rad(ctf["dfang"])
    dataset.save(str(out))


def _save_aberration_agreement(
    path: Path,
    names: list[str],
    a: np.ndarray,
    b: np.ndarray,
    correlation: list[float],
) -> None:
    """Half B's aberrations against half A's, one panel per term."""
    import matplotlib.pyplot as plt

    columns = len(names) // 2
    fig, axes = plt.subplots(2, columns, figsize=(3.2 * columns, 6.8), squeeze=False)
    for c, (ax, name) in enumerate(zip(axes.T.flat, names, strict=True)):
        both = np.r_[a[:, c], b[:, c]]
        low, high = np.percentile(both, [0.5, 99.5])
        margin = 0.1 * (high - low) or 0.1
        limits = (low - margin, high + margin)
        ax.axline((low, low), slope=1, color="0.5", lw=1)
        ax.scatter(a[:, c], b[:, c], s=5, alpha=0.3, lw=0)
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set(xlabel="half A (rad)", ylabel="half B (rad)")
        ax.set_title(f"{name}: r = {correlation[c]:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _priors(
    config: CTFRefinementConfig, free: list[tuple[Any, ...]], path: Path
) -> tuple[Any, dict[str, Any]]:
    """The priors both halves continue with, and what they were measured from."""
    import torch

    from specter.ghostbuster._joint_ctf_refinement import (
        ABERRATIONS,
        TERMS,
        shared_prior,
    )

    refined = sorted(i for term in config.exposure_terms() for i in TERMS[term])
    names = [ABERRATIONS[i] for i in refined]

    results: dict[str, Any] = {}
    astigmatism = None
    if config.astigmatism:
        _, i, j = np.intersect1d(free[0][0], free[1][0], return_indices=True)
        if len(i) < 3:
            raise ValueError(
                f"only {len(i)} astigmatism group(s) have particles in both halves; "
                "the size of the real errors cannot be estimated from so few."
            )
        a, b = free[0][2][i], free[1][2][j]
        noise = free[0][3][i], free[1][3][j]
        astigmatism, r = shared_prior(*map(torch.as_tensor, (a, b, *noise)))
        unit = free[0][7]  # Angstrom per radian
        width = [float(v) * unit for v in astigmatism.covariance.diagonal().sqrt()]
        console.print(
            f"  astigmatism varies by {width[0]:.0f} / {width[1]:.0f} Å between "
            f"micrographs (the halves agree at r = {float(r[0]):.3f} / {float(r[1]):.3f})"
        )
        correlation = (float(r[0]), float(r[1]))
        axes = ("at 0° and 90°", "at 45°")
        _save_agreement(path / "agreement.png", a * unit, b * unit, correlation, axes)
        results |= {"astigmatism_spread_A": width, "halfset_correlation": correlation}
    _, i, j = np.intersect1d(free[0][1], free[1][1], return_indices=True)
    enough = (free[0][6][i] >= _MIN_PARTICLES) & (free[1][6][j] >= _MIN_PARTICLES)
    i, j = i[enough], j[enough]
    if len(i) < _MIN_GROUPS:
        console.print(
            f"  {len(i)} exposure group(s) with {_MIN_PARTICLES} particles in each "
            "half: too few to measure a prior from, so each is fitted on its own"
        )
        return (astigmatism, None), results
    ea, eb = free[0][4][i][:, refined], free[1][4][j][:, refined]
    noise = free[0][5][i][:, refined], free[1][5][j][:, refined]
    prior, r = shared_prior(*map(torch.as_tensor, (ea, eb, *noise)))
    spread = prior.covariance.diagonal().sqrt()
    console.print("  aberrations, rad at the finest resolution:")
    for c, name in enumerate(names):
        console.print(
            f"    {name:<24} mean {float(prior.mean[c]):6.2f}   between groups "
            f"{float(spread[c]):5.2f}   halves agree at r = {float(r[c]):.2f}"
        )
    figure = path / "agreement_aberrations.png"
    _save_aberration_agreement(figure, names, ea, eb, r.tolist())
    results["aberrations_rad"] = {
        "mean": dict(zip(names, prior.mean.tolist(), strict=True)),
        "spread": dict(zip(names, spread.tolist(), strict=True)),
        "halfset_correlation": dict(zip(names, r.tolist(), strict=True)),
    }
    return (astigmatism, prior), results


def run_joint_ctf_refinement(config: CTFRefinementConfig, start: float) -> Path:
    """
    Refine aberrations per exposure group, with or without astigmatism.

    Called by `run_ctf_refinement`, which has validated `config`.

    Parameters
    ----------
    config : CTFRefinementConfig
        With at least one of its `CTFRefinementConfig.exposure_terms` on.
    start : float
        When the run began, for the elapsed time.

    Returns
    -------
    Path
        The refined ``particles.cs``, in the run directory.
    """
    import specter.jobs as jobs

    micrograph, exposure = particle_groups(config)
    from_zero = _starts_from_zero(config)
    sizes = np.bincount(np.unique(exposure, return_inverse=True)[1].reshape(-1))
    console.print(
        f"  {len(sizes)} exposure groups of {int(np.median(sizes))} particles (median)"
        + (
            f"  |  {int(micrograph.max()) + 1} astigmatism groups"
            if config.astigmatism
            else ""
        )
    )
    devices = list(parse_device(resolve_available_device(config.device)).devices)
    root = resolve_output_dir(config, "ctf_refinements", create=True, tracked=True)
    with jobs.Job(
        "ctf_refinements", config.project, job_id=config.job_id, base_dir=root
    ) as job:
        job.log(vars(config))
        context = multiprocessing.get_context("spawn")
        pipes: list[Any] = []
        processes: list[Any] = []
        for i, half in enumerate("AB"):
            here, there = context.Pipe()
            process = context.Process(
                target=_refine_half,
                args=(
                    config,
                    half,
                    devices[i % len(devices)],
                    micrograph,
                    exposure,
                    from_zero,
                    there,
                ),
            )
            process.start()
            there.close()  # so that a dead worker reads as end-of-file here
            pipes.append(here)
            processes.append(process)

        def gather() -> list[tuple[Any, ...]]:
            return [
                _receive(pipe, process, half)
                for pipe, process, half in zip(pipes, processes, "AB", strict=True)
            ]

        try:
            priors, results = _priors(config, gather(), job.dir)
            for pipe in pipes:
                pipe.send(priors)
            refined = gather()
            for pipe, other in zip(pipes, reversed(refined), strict=True):
                pipe.send(other)
            halves = gather()
        finally:
            for pipe in pipes:
                pipe.close()  # a half still waiting for a message ends here
            for process in processes:
                process.join(timeout=30 if process.exitcode is None else 0)
                if process.is_alive():
                    process.terminate()
        out = job.dir / "particles.cs"
        _write_csfile(config, out, halves)
        saved: dict[str, Any] = {}
        for half, (m, offset, e, values) in zip("AB", refined, strict=True):
            saved |= {f"groups_{half}": m, f"astigmatism_{half}": offset}
            saved |= {f"exposure_groups_{half}": e, f"aberrations_{half}": values}
        np.savez(job.dir / "corrections.npz", **saved)
        gains = [half[3] for half in halves]
        results["unseen_gain_per_particle"] = [float(g.mean()) for g in gains]
        errors = [float(g.std() / max(len(g), 1) ** 0.5) for g in gains]
        results["unseen_gain_error"] = errors
        results["passes"] = {"A": halves[0][4], "B": halves[1][4]}
        job.log({"results": results})
        for g, error, fitted, seen in zip(gains, errors, "BA", "AB", strict=True):
            console.print(
                f"  half {fitted}'s corrections on half {seen}'s particles: "
                f"log-likelihood {g.mean():+.3f} ± {error:.3f} per particle"
            )
        if min(float(g.mean()) - 2 * e for g, e in zip(gains, errors, strict=True)) < 0:
            warnings.warn(
                "The corrections do not clearly explain particles they were not "
                "fitted to better than the recorded values do.",
                stacklevel=2,
            )
    section("Done")
    console.print(f"  {out}  |  {format_elapsed(time.time() - start)}")
    console.print("  Reconstruct from this file to get the improved map.")
    return out
