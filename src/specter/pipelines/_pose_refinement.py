"""`specter refine poses`: per-particle rotation and shift against the two half maps."""

from __future__ import annotations

import multiprocessing
import time
import traceback
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from specter.config import PoseRefinementConfig, validate_config
from specter.devices import parse_device, resolve_available_device
from specter.progress import console, format_elapsed, section

from ._common import resolve_output_dir
from ._ctf_refinement import _receive

if TYPE_CHECKING:
    from multiprocessing.connection import Connection


def _refine_half(
    config: PoseRefinementConfig,
    half: Literal["A", "B"],
    device: str,
    pipe: Connection,
) -> None:
    """
    One half's refinement, in a process of its own.

    Sends ``("done", rows, quaternions, translations, rotation, shift, sigma,
    seconds)`` when finished, the corrections in degrees and Angstrom and
    ``sigma`` (n, 5) the standard deviations the particles' noise allows;
    ``("error", traceback)`` if anything fails.
    """
    try:
        import logging

        import torch

        import specter
        from specter.ghostbuster import Ghostbuster
        from specter.ghostbuster._pose_refinement import PoseRefiner
        from specter.io import extract_parameters_from_csfile
        from specter.settings import Propagation

        specter.set_verbosity(logging.INFO)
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
        model = model.to(torch.device(device))
        refiner = PoseRefiner(
            model,
            images,
            config.max_resolution,
            batchsize=config.batchsize,
            jacobian=config.jacobian,
        )
        rows = extract_parameters_from_csfile(
            config.cs_path, halfset=half, n_particles=config.n_particles
        )[8].numpy()
        start = time.time()
        result = refiner.refine(config.start_resolution)
        sigma = result.covariance.diagonal(dim1=1, dim2=2).clamp(min=0).sqrt()
        sigma[:, :3] = torch.rad2deg(sigma[:, :3])
        pipe.send(
            (
                "done",
                rows,
                model.rotations.cpu().numpy(),
                model.translations.cpu().numpy(),
                torch.rad2deg(result.rotation).numpy(),
                result.shift.numpy(),
                sigma.numpy(),
                time.time() - start,
            )
        )
    except Exception:  # noqa: BLE001 - reported by the parent, which raises
        pipe.send(("error", traceback.format_exc()))


def _rms(vectors: np.ndarray) -> float:
    """Root mean square length of the rows."""
    return float(np.sqrt((vectors.astype(np.float64) ** 2).sum(1).mean()))


def _save_corrections(path: Path, halves: list[tuple[Any, ...]]) -> None:
    """How far the particles moved, beside what their noise alone would move them."""
    import matplotlib.pyplot as plt

    moved = [np.concatenate([h[i] for h in halves]) for i in (3, 4)]
    sigma = np.concatenate([h[5] for h in halves])
    noise = (sigma[:, :3], sigma[:, 3:])
    labels = ("Rotation correction (degrees)", "Shift correction (Å)")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, values, spread, label in zip(axes, moved, noise, labels, strict=True):
        length = np.linalg.norm(values, axis=1)
        ax.hist(length, bins=80, range=(0, float(np.percentile(length, 99.5)) or 1.0))
        expected = float(np.sqrt((spread.astype(np.float64) ** 2).sum(1).mean()))
        ax.axvline(expected, color="0.2", lw=1, ls="--")
        ax.set(xlabel=label, ylabel="Particles")
        ax.set_title(f"RMS {_rms(values):.3f}; noise alone {expected:.3f} (dashed)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_pose_refinement(config: PoseRefinementConfig) -> Path:
    """
    Refine every particle's rotation and in-plane shift against two half maps.

    Parameters
    ----------
    config : PoseRefinementConfig
        Run configuration. Validated before any file is read.

    Returns
    -------
    Path
        The refined ``particles.cs``, in the run directory.

    Notes
    -----
    Each half is refined against its own map, in its own process, and the
    halves exchange nothing, so the half-map FSC of a reconstruction from the
    refined file stays a fair measure.

    Raises
    ------
    ValueError
        When the file names no images of its own or does not assign its
        particles to two halves.
    """
    from cryosparc.dataset import Dataset

    import specter.jobs as jobs
    from specter.io import write_poses_to_dataset

    validate_config(config)
    start = time.time()
    section("Pose refinement")
    source = Dataset.load(config.cs_path)
    if "blob/idx" not in source:
        raise ValueError(
            f"{Path(config.cs_path).name} carries no blob columns, so a refined "
            "copy of it could not be paired with its images. "
            "specter.io.write_row_ordered_csfile writes one that does."
        )
    split = np.asarray(source["alignments3D/split"])
    if len(np.unique(split)) != 2:
        raise ValueError("alignments3D/split must assign particles to both halves.")
    console.print(
        f"  {Path(config.cs_path).name}  |  20-{config.max_resolution:g} Å"
        f"  |  {config.scattering_model}"
    )
    devices = list(parse_device(resolve_available_device(config.device)).devices)
    root = resolve_output_dir(config, "pose_refinements", create=True, tracked=True)
    with jobs.Job(
        "pose_refinements", config.project, job_id=config.job_id, base_dir=root
    ) as job:
        job.log(vars(config))
        context = multiprocessing.get_context("spawn")
        pipes, processes = [], []
        for i, half in enumerate("AB"):
            here, there = context.Pipe()
            process = context.Process(
                target=_refine_half,
                args=(config, half, devices[i % len(devices)], there),
            )
            process.start()
            there.close()  # so that a dead worker reads as end-of-file here
            pipes.append(here)
            processes.append(process)
        try:
            halves = [
                _receive(pipe, process, half)
                for pipe, process, half in zip(pipes, processes, "AB", strict=True)
            ]
        finally:
            for process in processes:
                process.join(timeout=30 if process.exitcode is None else 0)
                if process.is_alive():
                    process.terminate()
        import torch

        for rows, quaternions, translations, *_ in halves:
            write_poses_to_dataset(
                source,
                rows,
                torch.as_tensor(quaternions),
                torch.as_tensor(translations),
            )
        out = job.dir / "particles.cs"
        source.save(str(out))
        np.savez(
            job.dir / "corrections.npz",
            **{
                f"{name}_{half}": h[i]
                for half, h in zip("AB", halves, strict=True)
                for i, name in (
                    (0, "rows"),
                    (3, "rotation"),
                    (4, "shift"),
                    (5, "sigma"),
                )
            },
        )
        _save_corrections(job.dir / "corrections.png", halves)
        rotation = np.concatenate([h[3] for h in halves])
        shift = np.concatenate([h[4] for h in halves])
        sigma = np.concatenate([h[5] for h in halves])
        noise = (_rms(sigma[:, :3]), _rms(sigma[:, 3:]))
        console.print(
            f"  rotations moved {_rms(rotation):.3f}° RMS (noise alone {noise[0]:.3f}°)"
            f"  |  shifts {_rms(shift):.3f} Å (noise alone {noise[1]:.3f} Å)"
        )
        if _rms(rotation) < 1.5 * noise[0] and _rms(shift) < 1.5 * noise[1]:
            warnings.warn(
                "The poses moved by little more than their own noise: the input "
                "poses were already as good as the particles determine them, and a "
                "reconstruction from the refined file is unlikely to improve.",
                stacklevel=2,
            )
        job.log(
            {
                "results": {
                    "rms_rotation_deg": _rms(rotation),
                    "rms_shift_A": _rms(shift),
                    "noise_rotation_deg": noise[0],
                    "noise_shift_A": noise[1],
                    "seconds": {"A": halves[0][6], "B": halves[1][6]},
                }
            }
        )
    section("Done")
    console.print(f"  {out}  |  {format_elapsed(time.time() - start)}")
    console.print("  Reconstruct from this file to get the improved map.")
    return out
