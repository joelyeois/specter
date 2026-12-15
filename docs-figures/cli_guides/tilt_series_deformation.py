"""
Figures and printed output for the specimen-deformation section of
docs/user-guide/tilt-series.md.

Builds one specimen with the shipped tomogram config, wide enough for a
±60° series, then images it twice with the shipped tilt-series config and
the same seed: once rigid and once bent as a dome. Both runs are
noiseless, so the difference between their tilts is the bend alone. The
plots read the ground truth the bent run writes beside its tilts: the
deflection map, the per-tilt record and the picks moved per tilt.

Run with: uv run python docs-figures/cli_guides/tilt_series_deformation.py
(about half an hour on one GPU). Set SPECTER_DOCS_WORKDIR to a directory that
already holds the three runs to redraw the figures without rerunning them.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from matplotlib.patches import Rectangle

from _common import PALETTE, REPO_ROOT, lowpass, run, save, show_image, write_text

BUILD = (
    "specter build tomogram --config configs/tomogram.toml --max_tilt_angle 60 "
    "--seed 1 --output_dir tomograms --filename tomogram"
)
IMAGE = (
    "specter simulate tiltseries --config configs/tiltseries.toml "
    "--volume_path tomograms/tomogram.mrc "
    "--min_tilt_angle -60 --max_tilt_angle 60 --n_tilts 13 "
    "--noise_model none --seed 1"
)
BEND = (
    "--deformation_model dome --deformation_height 200 "
    "--deformation_picks_dir tomograms"
)
GUIDE_COMMAND = """specter build tomogram --config configs/tomogram.toml \\
    --max_tilt_angle 60 --output_dir tomograms --filename tomogram

specter simulate tiltseries --config configs/tiltseries.toml \\
    --volume_path tomograms/tomogram.mrc \\
    --min_tilt_angle -60 --max_tilt_angle 60 \\
    --deformation_model dome --deformation_height 200 \\
    --deformation_picks_dir tomograms"""

reuse = os.environ.get("SPECTER_DOCS_WORKDIR")
workdir = Path(reuse) if reuse else Path(tempfile.mkdtemp(prefix="specter-guide-bend-"))
if not reuse:
    (workdir / "configs").mkdir()
    for name in ("tiltseries.toml", "tomogram.toml"):
        shutil.copy(REPO_ROOT / "configs" / name, workdir / "configs")
    run(BUILD, workdir)
    run(f"{IMAGE} --output_dir rigid", workdir)
    run(f"{IMAGE} {BEND} --output_dir bent", workdir)
write_text("tilt_series-deformation-command", GUIDE_COMMAND + "\n")

record = json.loads((workdir / "bent" / "tilt_series_deformation.json").read_text())
write_text(
    "tilt_series-deformation-json",
    json.dumps(
        {
            **{k: v for k, v in record.items() if k not in ("tilts", "kinematics")},
            "tilts": record["tilts"][:2] + ["..."],
        },
        indent=2,
    )
    + "\n",
)
deflection = mrcfile.read(workdir / "bent" / "tilt_series_deflection.mrc")[0]
rigid = mrcfile.read(workdir / "rigid" / "tilt_series.mrcs").astype(np.float64)
bent = mrcfile.read(workdir / "bent" / "tilt_series.mrcs").astype(np.float64)
dx = float(record["voxel_size"])
angles = np.array([t["angle"] for t in record["tilts"]])
fractions = np.array([t["fraction"] for t in record["tilts"]])
doses = np.array([t["dose"] for t in record["tilts"]])


def locations(path: Path) -> np.ndarray:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return np.array([[r["location"][k] for k in "xyz"] for r in rows])


sources = sorted((workdir / "tomograms").glob("*.ndjson"))
start = np.concatenate([locations(p) for p in sources])
moves = []
for i in range(len(angles)):
    folder = workdir / "bent" / "tilt_series_picks" / f"tilt_{i:03d}"
    moves.append(np.concatenate([locations(folder / p.name) for p in sources]) - start)
moves = np.array(moves)  # (tilts, picks, xyz) in Å
# Only the picks inside the field of view the tilts image: the volume is
# widened across the tilt axis to hold what a tilted view passes through.
field = rigid.shape[-1] * dx
centre = np.array(record["origin_voxel_zyx"][::-1]) * dx
inside = np.all(np.abs(start[:, :2] - centre[:2]) < field / 2, axis=1)
start, moves = start[inside], moves[:, inside]

# --- The bend and how far the specimen moves --------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), width_ratios=[1.7, 1, 1])
im = show_image(
    axes[0],
    deflection,
    title="Deflection of the midplane",
    cmap="viridis",
    pixel_size=dx,
    scalebar=1000.0,
)
ny_map, nx_map = deflection.shape
half = rigid.shape[-1] / 2
axes[0].add_patch(
    Rectangle(
        (nx_map / 2 - half, ny_map / 2 - half),
        2 * half,
        2 * half,
        fill=False,
        ec="white",
        lw=1.2,
        ls="--",
    )
)
cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
cb.set_label("w (Å)")

ax = axes[1]
ax.plot(doses, fractions, "o-", color=PALETTE[0], ms=4)
ax.set(
    xlabel="Accumulated exposure at the tilt (e⁻/Å²)",
    ylabel="Fraction of the bend imaged",
    title="Growth of the bend",
    ylim=(0, 1.05),
)
for i in (0, 1):
    ax.annotate(
        f"{angles[i]:+.0f}°",
        (doses[i], fractions[i]),
        textcoords="offset points",
        xytext=(8, -4),
        fontsize=8,
    )

ax = axes[2]
lateral = np.linalg.norm(moves[..., :2], axis=-1)
vertical = moves[..., 2]
ax.plot(
    angles,
    np.median(vertical, axis=1),
    "o-",
    color=PALETTE[0],
    ms=4,
    label="vertical, median",
)
ax.plot(
    angles,
    np.median(lateral, axis=1),
    "o-",
    color=PALETTE[1],
    ms=4,
    label="lateral, median",
)
ax.fill_between(
    angles,
    np.percentile(vertical, 5, axis=1),
    np.percentile(vertical, 95, axis=1),
    color=PALETTE[0],
    alpha=0.2,
    lw=0,
)
ax.set(
    xlabel="Tilt angle (°)",
    ylabel="Displacement of the picks (Å)",
    title=f"{start.shape[0]:,} picks in the field, 5–95% shaded",
)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "tilt_series-deformation")

# --- What the bend does to the tilts ----------------------------------------
PATCH, STEP = 160, 120  # px


def patch_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """The shift of `b` against `a`, (dy, dx) in pixels, by phase correlation."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * window)
    fb = np.fft.fft2((b - b.mean()) * window)
    cross = fb * np.conj(fa)
    corr = np.fft.fftshift(np.fft.ifft2(cross / (np.abs(cross) + 1e-12)).real)
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    c = a.shape[0] // 2
    sub = []
    for line, p in ((corr[:, px], py), (corr[py, :], px)):
        left, mid, right = line[p - 1], line[p], line[p + 1]
        sub.append(p + 0.5 * (left - right) / (left - 2 * mid + right) - c)
    return sub[0], sub[1]


show = [0, len(angles) // 2, len(angles) - 1]
n = rigid.shape[-1]
centres = np.arange(PATCH // 2 + 40, n - PATCH // 2 - 40 + 1, STEP)
fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4))
lines = []
for ax, i in zip(axes, show):
    a = lowpass(rigid[i], dx, 25.0)
    b = lowpass(bent[i], dx, 25.0)
    show_image(
        ax,
        b,
        pixel_size=dx,
        scalebar=1000.0 if i == show[0] else None,
        cmap="gray",
        **{k: v for k, v in zip(("vmin", "vmax"), np.percentile(b, [1, 99]))},
    )
    shifts = []
    for y in centres:
        for x in centres:
            sl = (
                slice(y - PATCH // 2, y + PATCH // 2),
                slice(x - PATCH // 2, x + PATCH // 2),
            )
            dy, dxp = patch_shift(a[sl], b[sl])
            shifts.append((x, y, dxp, dy))
    s = np.array(shifts)
    magnitude = np.hypot(s[:, 2], s[:, 3]) * dx
    ax.quiver(
        s[:, 0],
        s[:, 1],
        s[:, 2],
        s[:, 3],
        color=PALETTE[1],
        angles="xy",
        scale_units="xy",
        scale=0.25,
        width=0.006,
    )
    ax.set_title(
        f"{angles[i]:+.0f}°: image shift median {np.median(magnitude):.0f} Å, "
        f"max {magnitude.max():.0f} Å",
        fontsize=10,
    )
    lines.append(
        f"{angles[i]:+5.0f}°  bend fraction {fractions[i]:.2f}  "
        f"image shift median {np.median(magnitude):5.1f} Å  max {magnitude.max():5.1f} Å"
    )
fig.tight_layout()
save(fig, "tilt_series-deformation-tilts")
write_text("tilt_series-deformation-shifts", "\n".join(lines) + "\n")

if not reuse:
    shutil.rmtree(workdir)
