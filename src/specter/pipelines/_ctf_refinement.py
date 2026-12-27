"""`specter refine ctf`: CTF terms refined against the two half maps."""

from __future__ import annotations

import multiprocessing
import time
import traceback
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from specter.config import CTFRefinementConfig, validate_config
from specter.devices import parse_device, resolve_available_device
from specter.progress import console, format_elapsed, section

from ._common import resolve_output_dir

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from specter.io import ParticleFile

#: Steps without a prior, whose half-to-half covariance gives its width.
_FREE_ITERATIONS = 2


def half_devices(device: str) -> list[str]:
    """The device of each half, A then B; one device serves both."""
    devices = list(parse_device(resolve_available_device(device)).devices)
    if len(devices) > 2:
        warnings.warn(
            f"a refinement runs one process per half, so only {devices[0]} and "
            f"{devices[1]} of the {len(devices)} devices given are used.",
            stacklevel=3,
        )
    return [devices[0], devices[1 % len(devices)]]


def astigmatism_groups(config: CTFRefinementConfig) -> np.ndarray:
    """
    Every row's astigmatism group, numbered from 0.

    Raises
    ------
    ValueError
        When the file lacks the columns, naming the option that works instead.
    """
    from specter.io import particle_ctf_groups

    try:
        return particle_ctf_groups(config.particle_path, config.ctf_groups)
    except ValueError as exc:
        if config.ctf_groups == "micrograph" and exposure_groups(config) is not None:
            advice = (
                "Add --ctf_groups exposure_group for one astigmatism correction per "
                "exposure group, which is coarser"
            )
        else:
            advice = (
                "Astigmatism cannot be refined from this file. --astigmatism false "
                "with --beam_tilt, --trefoil or --tetrafoil still can be"
            )
        raise ValueError(
            f"{exc} {advice}, or restore the missing column from an earlier "
            "particle file."
        ) from exc


def _refine_half(
    config: CTFRefinementConfig,
    half: Literal["A", "B"],
    device: str,
    pipe: Connection,
) -> None:
    """
    One half's refinement, in a process of its own.

    Sends ``("free", groups, corrections)`` after the steps without a prior,
    waits for the prior's width, and sends ``("done", groups, corrections,
    dfu, dfv, dfang, rows, passes)`` once converged; ``("error", traceback)``
    if anything fails. The width is all the halves share.
    """
    try:
        import torch

        from specter.ghostbuster import Ghostbuster
        from specter.ghostbuster._ctf_refinement import AstigmatismRefiner
        from specter.io import extract_particle_parameters, particle_ctf_groups
        from specter.settings import Propagation

        ghostbuster = Ghostbuster(
            cs_path=config.particle_path,
            images_path=config.images_path,
            dose=config.dose,
            image_units=config.image_units,
            address_by_blob_idx=config.address_by_blob_idx,
            halfset=half,
            n_particles=config.n_particles,
            init_volume=config.map_A if half == "A" else config.map_B,
            ctf_groups=config.ctf_groups,
            propagation=Propagation(
                scattering_model=config.scattering_model,
                ews_curvature_sign=config.ews_curvature_sign,
            ),
        )
        images = ghostbuster._images
        model, _ = ghostbuster._build_reconstructor_and_loader(
            images, ghostbuster._voxel_size, 1
        )
        refiner = AstigmatismRefiner(
            model.to(torch.device(device)), images, config.max_resolution
        )
        rows = extract_particle_parameters(
            config.particle_path, halfset=half, n_particles=config.n_particles
        )[8].numpy()
        groups = np.unique(
            particle_ctf_groups(config.particle_path, config.ctf_groups)[rows]
        )

        def corrections() -> np.ndarray:
            return refiner.offset.detach().cpu().numpy()

        def stage(name: str, **options: Any) -> dict[str, Any]:
            start, shown = time.time(), [0.0]

            def report(done: float) -> None:
                if done - shown[0] >= 0.25 and done < 1.0:
                    shown[0] = done
                    console.print(f"  half {half}  {name}: {done:.0%}")

            result = refiner.refine(report=report, **options)
            seconds = time.time() - start
            console.print(
                f"  half {half}  {name}: {result.iterations:.1f} steps per group, "
                f"last RMS step {result.rms_step:.2f} Å  |  {format_elapsed(seconds)}"
            )
            return {"stage": name, **vars(result), "seconds": seconds}

        passes = [stage("measuring errors", max_iterations=_FREE_ITERATIONS)]
        pipe.send(("free", groups, corrections()))
        tau: tuple[float, float] | None = pipe.recv()
        if tau is None:
            return
        passes.append(stage("refining", tau=tau))
        ctf = {k: v.numpy() for k, v in model.refined_ctf().items()}
        result = (ctf["dfu"], ctf["dfv"], ctf["dfang"], rows, passes)
        pipe.send(("done", groups, corrections(), *result))
    except Exception:  # noqa: BLE001 - reported by the parent, which raises
        pipe.send(("error", traceback.format_exc()))


def _receive(pipe: Connection, process: Any, half: str) -> tuple[Any, ...]:
    """The half's next message; raises when it failed or died."""
    while not pipe.poll(5.0):
        if not process.is_alive() and not pipe.poll(0):
            raise RuntimeError(
                f"half {half} exited with code {process.exitcode} before finishing."
            )
    try:
        message = pipe.recv()
    except EOFError as exc:
        raise RuntimeError(f"half {half} exited before finishing.") from exc
    if message[0] == "error":
        raise RuntimeError(f"half {half} failed:\n{message[1]}")
    return tuple(message[1:])


def exposure_groups(config: CTFRefinementConfig) -> np.ndarray | None:
    """Every row's exposure group, numbered from 0, or None without the column."""
    from specter.io import particle_ctf_groups

    try:
        return particle_ctf_groups(config.particle_path, "exposure_group")
    except ValueError:
        return None


def open_refinable(path: str) -> ParticleFile:
    """
    The particle file, checked to be one that a refinement can work from.

    Raises
    ------
    ValueError
        When it names no images of its own, or does not assign its particles to
        two half-sets.
    """
    from specter.io import open_particle_file

    source = open_particle_file(path)
    if not source.names_images():
        raise ValueError(
            f"{Path(path).name} does not say which image each row is (blob/idx or "
            "rlnImageName), so a refined copy of it could not be paired with its "
            "images. specter.io.write_row_ordered_csfile writes a .cs file that does."
        )
    halves = source.halves()
    if halves is None or len(np.unique(halves)) != 2:
        raise ValueError(
            f"{Path(path).name} must assign its particles to two half-sets "
            "(alignments3D/split or rlnRandomSubset)."
        )
    return source


def _save_agreement(
    path: Path,
    a: np.ndarray,
    b: np.ndarray,
    correlation: tuple[float, float],
    names: tuple[str, str] = ("along the axis", "at 45° to it"),
) -> None:
    """Half B's corrections against half A's: the evidence that they are real."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for c, name in enumerate(names):
        ax = axes[c]
        limit = float(np.percentile(np.abs(np.r_[a[:, c], b[:, c]]), 99.5)) * 1.1 or 1.0
        ax.axline((0, 0), slope=1, color="0.5", lw=1)
        ax.scatter(a[:, c], b[:, c], s=5, alpha=0.3, lw=0)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.set(xlabel="half A (Å)", ylabel="half B (Å)")
        ax.set_title(f"Astigmatism {name}: r = {correlation[c]:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_ctf_refinement(config: CTFRefinementConfig) -> Path:
    """
    Refine CTF terms against two half maps.

    Astigmatism is refined per micrograph, beam tilt, trefoil and
    tetrafoil per exposure group; whichever `config` switches on
    are solved for together.

    Parameters
    ----------
    config : CTFRefinementConfig
        Run configuration. Validated before any file is read.

    Returns
    -------
    Path
        The refined ``particles.cs`` or ``particles.star``, as the input was, in the
        run directory.

    Notes
    -----
    Each half is refined against its own map. The first steps run without a
    prior; the covariance between the two halves' corrections then gives the
    spread of the real errors, which becomes the standard deviation of the
    prior for the steps that follow. That number is all the halves exchange.

    Raises
    ------
    ValueError
        When no term is switched on, when the file names no images of its own, when a half holds no
        particles, or when the halves share too few groups.
    """
    import torch

    import specter.jobs as jobs
    from specter.ghostbuster._ctf_refinement import prior_width

    validate_config(config)
    terms = ("astigmatism",) * config.astigmatism + config.exposure_terms()
    if not terms:
        raise ValueError(
            "nothing to refine: switch on at least one of astigmatism, beam_tilt, "
            "trefoil and tetrafoil."
        )
    start = time.time()
    section("CTF refinement")
    source = open_refinable(config.particle_path)
    console.print(
        f"  {Path(config.particle_path).name}  |  {', '.join(terms).replace('_', ' ')}  |  "
        f"20-{config.max_resolution:g} Å  |  {config.scattering_model}"
    )
    if config.astigmatism:
        astigmatism_groups(config)  # before the images are read
        console.print(
            f"  one astigmatism correction per {config.ctf_groups.replace('_', ' ')}"
        )
    if config.exposure_terms():
        from ._joint_ctf_refinement import run_joint_ctf_refinement

        return run_joint_ctf_refinement(config, start)
    devices = half_devices(config.device)
    root = resolve_output_dir(config, "ctf_refinements", create=True, tracked=True)
    with jobs.Job(
        "ctf_refinements", config.project, job_id=config.job_id, base_dir=root
    ) as job:
        job.log(vars(config))
        context = multiprocessing.get_context("spawn")
        pipes, processes = [], []
        for i, half in enumerate("AB"):
            here, there = context.Pipe()
            process = context.Process(
                target=_refine_half,
                args=(config, half, devices[i], there),
            )
            process.start()
            there.close()  # so that a dead worker reads as end-of-file here
            pipes.append(here)
            processes.append(process)
        try:
            free = [
                _receive(pipe, process, half)
                for pipe, process, half in zip(pipes, processes, "AB", strict=True)
            ]
            _, ia, ib = np.intersect1d(free[0][0], free[1][0], return_indices=True)
            if len(ia) < 3:
                raise ValueError(
                    f"only {len(ia)} group(s) have particles in both halves; the "
                    "size of the real errors cannot be estimated from so few."
                )
            a, b = free[0][1][ia], free[1][1][ib]
            tau, correlation = prior_width(torch.as_tensor(a), torch.as_tensor(b))
            console.print(
                f"  real error per micrograph {tau[0]:.1f} / {tau[1]:.1f} Å "
                f"(the halves agree at r = {correlation[0]:.2f} / {correlation[1]:.2f})"
            )
            if min(correlation) < 0.3:
                warnings.warn(
                    "The two halves' corrections barely agree, so most of what was "
                    "fitted is noise; the prior keeps the applied corrections small.",
                    stacklevel=2,
                )
            for pipe in pipes:
                # A vanishing width would divide by zero; this one allows nothing.
                pipe.send((max(tau[0], 1e-3), max(tau[1], 1e-3)))
            halves = [
                _receive(pipe, process, half)
                for pipe, process, half in zip(pipes, processes, "AB", strict=True)
            ]
        finally:
            for process in processes:
                process.join(timeout=30 if process.exitcode is None else 0)
                if process.is_alive():
                    process.terminate()
        out = job.dir / f"particles{source.suffix}"
        for _, _, dfu, dfv, dfang, rows, _ in halves:
            source.write_defocus(rows, dfu, dfv, dfang)
        source.save(out)
        np.savez(
            job.dir / "corrections.npz",
            groups_A=halves[0][0],
            groups_B=halves[1][0],
            astigmatism_A=halves[0][1],
            astigmatism_B=halves[1][1],
        )
        _save_agreement(job.dir / "agreement.png", a, b, correlation)
        job.log(
            {
                "results": {
                    "prior_width_A": tau,
                    "halfset_correlation": correlation,
                    "rms_correction_A": [
                        float(np.sqrt((h[1] ** 2).sum(1).mean())) for h in halves
                    ],
                    "passes": {"A": halves[0][6], "B": halves[1][6]},
                }
            }
        )
    section("Done")
    console.print(f"  {out}  |  {format_elapsed(time.time() - start)}")
    console.print("  Reconstruct from this file to get the improved map.")
    return out
