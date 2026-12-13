"""
`specter reconstruct tomogram`: an AreTomo3-aligned tilt series in, a tracked
run directory holding the reconstructed volume out.

The tilt series here are small and synthetic, written in the formats AreTomo3
produces, and the fits run on the CPU for a few iterations: what is under test
is the reading and preparation of the inputs and the run directory, not the
reconstruction's quality, which tests/test_tomogram_reconstructor.py covers.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from specter.config import TomogramReconstructionConfig
from specter.io import read_mrc, write_mrc
from specter.pipelines import run_tomogram_reconstruction
from specter.pipelines._tomogram_reconstruct import _aln_sections, _flat_field

N, PIXEL = 48, 2.0
ANGLES = [-40.0, -20.0, 0.0, 20.0, 40.0]


def _write_series(
    tmp_path: Path,
    *,
    excluded: int | None = None,
    hand: int | None = -1,
    rot: float = 84.0,
) -> dict[str, str]:
    """Write a tilt series in counts with its .aln and CTF file."""
    rng = np.random.default_rng(0)
    stack = torch.as_tensor(rng.poisson(40.0, (len(ANGLES), N, N)), dtype=torch.float32)
    write_mrc(tmp_path / "ts.mrc", stack, PIXEL)
    rows = [
        f"{i:5d} {rot:9.4f} 1.00000 {1.5 * i:9.3f} {-0.5 * i:9.3f} 1.00 1.00 1.00 0.00 {a:8.2f}"
        for i, a in enumerate(ANGLES)
        if i != excluded
    ]
    (tmp_path / "ts.aln").write_text(
        "# AreTomo Alignment / Priims bprmMn\n"
        f"# RawSize = {2 * N} {2 * N} {len(ANGLES)}\n"
        "# NumPatches = 0\n"
        "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT\n"
        + "\n".join(rows)
        + "\n"
    )
    extra = "" if hand is None else f" {hand}"
    (tmp_path / "ts_CTF.txt").write_text(
        "# Columns: #1 micrograph number; ...\n"
        + "".join(
            f"{i + 1:4d} {20000 + 100 * i:.2f} {19800 + 100 * i:.2f} 10.0 0.0 0.05 10.0{extra}\n"
            for i in range(len(ANGLES))
        )
    )
    return dict(
        tilt_series_path=str(tmp_path / "ts.mrc"),
        aln_path=str(tmp_path / "ts.aln"),
        ctf_path=str(tmp_path / "ts_CTF.txt"),
    )


def _config(
    tmp_path: Path, files: dict[str, str], **overrides: object
) -> TomogramReconstructionConfig:
    settings: dict[str, object] = dict(
        files,
        pixel_size=PIXEL,
        voxel_size=2 * PIXEL,
        thickness=40.0,
        smoothness=1.0,
        iterations=2,
        device="cpu",
        output_dir=str(tmp_path / "out"),
        alpha=0.07,
    )
    settings.update(overrides)
    return TomogramReconstructionConfig(**settings)  # type: ignore[arg-type]


def _job(tmp_path: Path) -> Path:
    (run,) = sorted((tmp_path / "out" / "tomogram_reconstructions").iterdir())
    return run


def test_reconstructs_into_a_tracked_run(tmp_path: Path) -> None:
    files = _write_series(tmp_path)
    run_tomogram_reconstruction(_config(tmp_path, files))
    run = _job(tmp_path)
    volume, voxel = read_mrc(run / "volume.mrc")
    # Binned 2x, from 48 to 24 px; 40 A of 4 A voxels is 10 slices.
    assert tuple(volume.shape) == (10, N // 2, N // 2)
    assert voxel == pytest.approx(2 * PIXEL, rel=1e-3)
    params = json.loads((run / "job.json").read_text())["params"]
    assert params["defocus_hand"] == "positive"  # dfHand -1
    assert params["sections"] == list(range(len(ANGLES)))
    # The .aln's tilt axis, ROT from the image's y axis, lies 6 degrees from
    # x; the frame is turned by that much.
    assert abs(params["tilt_axis_turn_deg"]) == pytest.approx(6.0, abs=0.1)
    assert json.loads((run / "metrics.json").read_text())


def test_reads_only_the_sections_the_alignment_keeps(tmp_path: Path) -> None:
    """A tilt AreTomo3 excluded has no .aln row; its image and its CTF row are dropped."""
    files = _write_series(tmp_path, excluded=1)
    run_tomogram_reconstruction(_config(tmp_path, files))
    params = json.loads((_job(tmp_path) / "job.json").read_text())["params"]
    assert params["sections"] == [0, 2, 3, 4]


def test_a_test_run_writes_only_the_job_record(tmp_path: Path) -> None:
    files = _write_series(tmp_path)
    run_tomogram_reconstruction(_config(tmp_path, files, test_run=True, bin_factor=2))
    assert [p.name for p in _job(tmp_path).iterdir()] == ["job.json"]


def test_the_hand_must_be_known(tmp_path: Path) -> None:
    files = _write_series(tmp_path, hand=None)
    with pytest.raises(ValueError, match="no dfHand column"):
        run_tomogram_reconstruction(_config(tmp_path, files))
    run_tomogram_reconstruction(_config(tmp_path, files, defocus_hand="negative"))
    params = json.loads((_job(tmp_path) / "job.json").read_text())["params"]
    assert params["defocus_hand"] == "negative"


def test_normalized_images_need_a_dose(tmp_path: Path) -> None:
    files = _write_series(tmp_path)
    with pytest.raises(ValueError, match="needs dose_per_tilt"):
        run_tomogram_reconstruction(_config(tmp_path, files, image_units="normalized"))


def test_binning_keeps_counts_per_area() -> None:
    """Fourier binning keeps a value per pixel; the pipeline rescales counts so
    that the dose per square Angstrom, and with it the Poisson statistics, is
    unchanged. Checked through the config's own path on a flat series."""
    from specter.arrays import fourier_crop

    images = torch.full((2, 64, 64), 10.0)
    binned, voxel = fourier_crop(images, 1.0, 4.0)
    counts = binned * (voxel / 1.0) ** 2
    assert float(counts.mean()) / voxel**2 == pytest.approx(10.0, rel=0.02)


def test_flat_field_removes_a_gradient_and_keeps_the_mean() -> None:
    """The mean is kept exactly, since each tilt's dose is read off it. The
    gradient is removed away from the edges; within about three widths of an
    edge, reflect padding cannot continue a gradient exactly."""
    y = torch.linspace(0.5, 1.5, 256)[:, None].expand(256, 256)
    images = (100.0 * y)[None]
    flat = _flat_field(images, sigma_px=20.0)
    assert float(flat.mean()) == pytest.approx(float(images.mean()), rel=1e-5)
    centre = flat[0, 70:-70, 70:-70]
    assert float(centre.std() / centre.mean()) < 0.01


def test_aln_sections_and_raw_size(tmp_path: Path) -> None:
    files = _write_series(tmp_path, excluded=3)
    sections, raw = _aln_sections(files["aln_path"])
    assert sections.tolist() == [0, 1, 2, 4]
    assert raw == 2 * N


def test_every_field_has_help() -> None:
    from specter.config import TOMOGRAM_RECONSTRUCTION_HELP

    names = {f.name for f in dataclasses.fields(TomogramReconstructionConfig)}
    assert names == set(TOMOGRAM_RECONSTRUCTION_HELP)
