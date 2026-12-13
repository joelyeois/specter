"""Tomogram reconstruction pipeline: `TomogramReconstructionConfig` in, a
tracked run directory holding the reconstructed volume out.

Drives `specter.ghostbuster.TomogramGhostbuster`. What this module adds is
reading an AreTomo3-aligned tilt series into the poses, shifts and defocus
that class takes, preparing the images (flat-fielding, Fourier binning to the
reconstruction's voxel size), turning the volume frame so the tilt axis lies
along a volume axis, and a numbered run directory through `specter.jobs`.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from specter.config import TomogramReconstructionConfig, validate_config
from specter.progress import console, format_elapsed, section

from ..devices import parse_device, resolve_available_device
from ._common import resolve_output_dir

#: The job type: the folder the numbered runs are created in.
JOB_TYPE = "tomogram_reconstructions"


def _aln_sections(aln_file: str) -> tuple[np.ndarray, int]:
    """
    The stack sections an AreTomo3 ``.aln`` aligns, and its raw image width.

    Returns the 0-based ``SEC`` column of the global alignment, one entry per
    aligned tilt (a tilt AreTomo3 excluded has no row), and the width from
    the ``RawSize`` line, the image size its shifts are measured in.
    """
    sections: list[int] = []
    raw_width = 0
    with open(aln_file) as fh:
        for line in fh:
            text = line.strip()
            if text.startswith("# RawSize"):
                raw_width = int(text.split("=")[1].split()[0])
            elif "Local Alignment" in text:
                break
            elif text and not text.startswith("#"):
                sections.append(int(float(text.split()[0])))
    if not sections:
        raise ValueError(f"{aln_file} has no global alignment rows")
    if raw_width <= 0:
        raise ValueError(f"{aln_file} has no RawSize line")
    return np.asarray(sections), raw_width


def _flat_field(images: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """
    Each image divided by a Gaussian-smoothed copy of itself, times its mean.

    A Fourier-space Gaussian on a reflect-padded image, so the edges are not
    darkened. Uneven illumination differs from tilt to tilt, and a
    reconstruction that fits it puts arcs about the tilt axis into the
    volume.
    """
    n, h, w = images.shape
    pad = int(min(3 * sigma_px, h - 1, w - 1))
    padded = torch.nn.functional.pad(
        images[:, None], (pad, pad, pad, pad), mode="reflect"
    )[:, 0]
    ky = torch.fft.fftfreq(padded.shape[-2])[:, None]
    kx = torch.fft.rfftfreq(padded.shape[-1])[None, :]
    kernel = torch.exp(-2 * (np.pi * sigma_px) ** 2 * (ky**2 + kx**2))
    smooth = torch.fft.irfftn(
        torch.fft.rfftn(padded, dim=(-2, -1)) * kernel,
        s=padded.shape[-2:],
        dim=(-2, -1),
    )
    smooth = smooth[:, pad : pad + h, pad : pad + w]
    mean = images.mean(dim=(-2, -1), keepdim=True)
    ratio = images / smooth.clamp_min(1e-6 * float(mean.mean()))
    # Each tilt keeps its mean exactly: its dose is read off it.
    return ratio / ratio.mean(dim=(-2, -1), keepdim=True) * mean


def _load_series(config: TomogramReconstructionConfig) -> dict[str, Any]:
    """Read the tilt series and its AreTomo3 files into `TomogramGhostbuster`'s inputs."""
    from specter.arrays import fourier_crop
    from specter.io import read_mrc
    from specter.tilt import read_aretomo3_aln, read_aretomo3_ctf, turn_to_tilt_axis

    stack, _ = read_mrc(config.tilt_series_path)
    if stack.ndim != 3:
        raise ValueError(
            f"{config.tilt_series_path} is not a stack of images: shape {tuple(stack.shape)}"
        )
    n_sections, height, width = stack.shape
    if height != width:
        raise ValueError(
            f"{config.tilt_series_path} has {height} x {width} images; the reconstructor needs square images"
        )
    sections, raw_width = _aln_sections(config.aln_path)
    if sections.max() >= n_sections:
        raise ValueError(
            f"{config.aln_path} aligns section {sections.max()}, but {config.tilt_series_path} "
            f"has {n_sections} sections"
        )
    # The .aln's shifts are in pixels of its RawSize images; the stack may be binned.
    quaternions, translations = read_aretomo3_aln(
        config.aln_path, pixel_size=config.pixel_size * width / raw_width
    )

    ctf, file_hand = read_aretomo3_ctf(config.ctf_path)
    rows = len(ctf["dfu"])
    if rows == n_sections:
        ctf = {k: v[torch.as_tensor(sections)] for k, v in ctf.items()}
    elif rows != len(sections):
        raise ValueError(
            f"{config.ctf_path} has {rows} rows; expected one per section of the tilt "
            f"series ({n_sections}) or one per aligned tilt ({len(sections)})"
        )
    ctf["cs"] = torch.full_like(ctf["dfu"], config.cs * 1e7)  # mm -> Angstrom
    hand = file_hand if config.defocus_hand == "auto" else config.defocus_hand
    if hand is None:
        raise ValueError(
            f"{config.ctf_path} has no dfHand column; set defocus_hand to "
            "'negative' or 'positive'"
        )

    images = stack[torch.as_tensor(sections)].float()
    if config.image_units == "counts" and config.flat_field > 0:
        images = _flat_field(images, config.flat_field / config.pixel_size)
    voxel = config.pixel_size
    if config.voxel_size is not None and config.voxel_size > config.pixel_size:
        images, voxel = fourier_crop(images, config.pixel_size, config.voxel_size)
        if config.image_units == "counts":
            # Fourier cropping keeps the value per pixel; counts add over
            # the larger pixel.
            images = images * (voxel / config.pixel_size) ** 2
    quaternions, turn = turn_to_tilt_axis(quaternions, "x")
    return dict(
        images=images,
        voxel=float(voxel),
        quaternions=quaternions,
        translations=translations,
        ctf=ctf,
        hand=hand,
        turn_deg=float(turn),
        sections=sections.tolist(),
    )


def run_tomogram_reconstruction(config: TomogramReconstructionConfig) -> None:
    """
    Reconstruct a tomogram from an AreTomo3-aligned tilt series.

    Parameters
    ----------
    config : TomogramReconstructionConfig
        Run configuration. Validated before any file is read.

    Notes
    -----
    The run directory receives ``volume.mrc`` (the part of the volume under
    the images, in a frame turned about z so that the tilt axis lies along
    x; the turn is recorded in ``job.json`` as ``tilt_axis_turn_deg``),
    ``metrics.json`` (the solver's log) and ``params.json``. A test run
    writes only ``job.json``.
    """
    import specter.jobs as jobs
    from specter.ghostbuster import TomogramGhostbuster
    from specter.settings import Propagation

    validate_config(config)
    if config.image_units == "normalized" and config.dose_per_tilt is None:
        raise ValueError(
            "image_units 'normalized' needs dose_per_tilt: a normalised "
            "series is mapped back to counts from the dose"
        )
    start = time.time()
    section("Tomogram reconstruction")
    device = parse_device(resolve_available_device(config.device)).ghostbuster_target()
    root = resolve_output_dir(config, JOB_TYPE, create=True, tracked=True)

    data = _load_series(config)
    n_tilts = len(data["images"])
    nz = max(1, round(config.thickness / data["voxel"]))
    console.print(
        f"  {Path(config.tilt_series_path).name}  |  {n_tilts} tilts  |  "
        f"{data['voxel']:.3f} A per voxel, {nz} slices  |  {config.scattering_model}, "
        f"defocus hand {data['hand']}  |  tilt axis turned {data['turn_deg']:+.2f} deg"
    )

    with jobs.Job(JOB_TYPE, config.project, job_id=config.job_id, base_dir=root) as job:
        job.log(
            {
                "config": dataclasses.asdict(config),
                "voxel_size": data["voxel"],
                "nz": nz,
                "defocus_hand": data["hand"],
                "tilt_axis_turn_deg": data["turn_deg"],
                "sections": data["sections"],
            }
        )
        pipeline = TomogramGhostbuster(
            data["images"],
            voxel_size=data["voxel"],
            voltage=config.voltage,
            ctf_params=data["ctf"],
            dose_per_angstrom=config.dose_per_tilt,
            quaternions=data["quaternions"],
            translations=data["translations"],
            nz=nz,
            # Every experimental validation of this path ran without
            # oversampling; it doubles the cost of the Rytov exponential.
            propagation=Propagation(
                scattering_model=config.scattering_model,
                alpha=config.alpha,
                oversample=1,
            ),
            image_units=config.image_units,
            extend=config.extend,
            solver="cg",
            iterations=config.iterations,
            smoothness=config.smoothness,
            tv_weight=config.tv_weight,
            tv_delta=config.tv_delta,
            tilt_batch=config.tilt_batch,
            defocus_hand=data["hand"],
            strips=config.strips,
            max_voxels=None if config.max_voxels is None else int(config.max_voxels),
            run_dir=None if config.test_run else job.dir,
        )
        if config.test_run:
            pipeline.test_run(bin_factor=config.bin_factor, device=device)
        else:
            pipeline.run(device=device)
        run_dir = job.dir

    section("Done")
    console.print(f"  {run_dir}  |  {format_elapsed(time.time() - start)}")
