"""
Figures and printed output for the ice-profile section of
docs/user-guide/micrograph.md.

Runs `specter simulate micrograph` once per ice geometry, with the flags the
guide lists, and plots the film each run was built in beside the micrograph
it wrote. The film is drawn from `build_ice_profile`, the function the
command itself calls, so the geometry panels show the surfaces the run used.

Run with: uv run python docs-figures/cli_guides/micrograph_profiles.py
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mrcfile
import numpy as np

from _common import PALETTE, clipped, lowpass, run, save, show_image

from specter.config import MicrographConfig
from specter.ice import IceProfile
from specter.pipelines._micrograph import build_ice_profile

PIXEL = 2.0  # Å/px
SIZE = 1024  # px, a 2048 Å field
BASE = (
    "specter simulate micrograph --pdb_source 6bdf "
    f"--micrograph_size {SIZE} --pixel_size {PIXEL:g} "
    "--defocus 15000 --dose 40 --seed 0 --device cuda"
)
CASES = {
    "flat": "--ice_thickness 500",
    "wedge": "--ice_profile wedge --ice_thickness_range 250,900 --pad_fft true",
    "meniscus": (
        "--ice_profile meniscus --ice_thickness 500 --ice_rim_thickness 1500 "
        "--ice_hole_offset 4500,0 --pad_fft true"
    ),
    "tilted": "--ice_thickness 500 --ice_tilt 0.1 --pad_fft true",
}
TITLES = {
    "flat": "flat",
    "wedge": "wedge, 250–900 Å",
    "meniscus": "meniscus, 4500 Å off-centre",
    "tilted": "flat, ice_tilt 0.1",
}


def profile_of(flags: str) -> IceProfile:
    """The profile `specter simulate micrograph` builds from these flags."""
    tokens = flags.split()
    fields: dict[str, object] = {}
    for key, value in zip(tokens[::2], tokens[1::2]):
        name = key.removeprefix("--")
        if name == "pad_fft":
            continue
        if name in ("ice_thickness_range", "ice_hole_offset"):
            fields[name] = [float(v) for v in value.split(",")]
        elif name == "ice_profile":
            fields[name] = value
        else:
            fields[name] = float(value)
    profile = build_ice_profile(MicrographConfig(pdb_source="6bdf", **fields))
    if profile is None:  # flat and level: the command passes no profile
        profile = IceProfile(mean_thickness=float(fields["ice_thickness"]))
    return profile


workdir = Path(tempfile.mkdtemp(prefix="specter-guide-ice-profiles-"))
images = {}
for name, flags in CASES.items():
    out = f"--output_dir {name}"
    run(f"{BASE} {flags} {out}", workdir)
    images[name] = mrcfile.read(workdir / name / "micrographs.mrcs")[0].astype(
        np.float64
    )
profiles = {name: profile_of(flags) for name, flags in CASES.items()}

# --- Geometry and image of each profile -------------------------------------
x = (np.arange(SIZE) - SIZE // 2) * PIXEL
fig, axes = plt.subplots(3, 4, figsize=(12.5, 9.2), height_ratios=[1, 0.55, 1])
vmax = max(float(p.thickness(SIZE, PIXEL).max()) for p in profiles.values())
for col, (name, profile) in enumerate(profiles.items()):
    t = profile.thickness(SIZE, PIXEL).numpy()
    im = show_image(
        axes[0, col],
        t,
        title=f"{TITLES[name]}\n{t.min():.0f}–{t.max():.0f} Å thick",
        cmap="Blues",
        vmin=0.0,
        vmax=vmax,
    )
    bottom, top = (s.numpy()[SIZE // 2] for s in profile.surfaces(SIZE, PIXEL))
    ax = axes[1, col]
    ax.fill_between(x / 10, bottom, top, color=PALETTE[0], alpha=0.35, lw=0)
    ax.plot(x / 10, bottom, color=PALETTE[0], lw=1)
    ax.plot(x / 10, top, color=PALETTE[0], lw=1)
    ax.axhline(0.0, color="0.6", ls=":", lw=1)
    ax.set(xlim=(x[0] / 10, x[-1] / 10), ylim=(-850, 850), xlabel="x (nm)")
    ax.set_xticks([-50, 0, 50])
    if col == 0:
        ax.set_ylabel("z (Å)")
    else:
        ax.set_yticklabels([])
    image = lowpass(images[name], PIXEL, 15.0)
    show_image(
        axes[2, col],
        image,
        pixel_size=PIXEL,
        scalebar=500.0 if col == 0 else None,
        **clipped(image),
    )
fig.subplots_adjust(hspace=0.35, wspace=0.08, right=0.9)
top = axes[0, -1].get_position()
cb = fig.colorbar(im, cax=fig.add_axes((0.915, top.y0, 0.012, top.height)))
cb.set_label("ice thickness (Å)")
axes[1, 0].set_title("cross-section through the centre row", loc="left", fontsize=9)
save(fig, "micrograph_profiles")

# --- Where a meniscus field sits in its hole --------------------------------
hole = profiles["meniscus"]
r = np.linspace(-1.05 * hole.hole_radius, 1.05 * hole.hole_radius, 1201)
frac = np.clip(np.abs(r) / hole.hole_radius, None, 1.0)
thick = hole.mean_thickness + (hole.rim_thickness - hole.mean_thickness) * frac**2
fig, ax = plt.subplots(figsize=(8.0, 2.6))
inside = np.abs(r) <= hole.hole_radius
ax.fill_between(
    r[inside] / 10,
    -thick[inside] / 2,
    thick[inside] / 2,
    color=PALETTE[0],
    alpha=0.35,
    lw=0,
)
for side in (-1, 1):
    ax.axvspan(
        side * hole.hole_radius / 10, side * 1.05 * hole.hole_radius / 10, color="0.75"
    )
for centre, label in (
    (0.0, "centred field"),
    (-hole.hole_offset[0], "field of the figure above"),
):
    lo, hi = (centre - SIZE * PIXEL / 2) / 10, (centre + SIZE * PIXEL / 2) / 10
    ax.axvspan(
        lo,
        hi,
        ymin=0.08,
        ymax=0.94,
        fill=False,
        ec=PALETTE[1] if centre else PALETTE[2],
        lw=1.5,
    )
    ax.text((lo + hi) / 2, -960, label, ha="center", va="bottom", fontsize=8)
ax.set(xlabel="distance across the hole (nm)", ylabel="z (Å)", ylim=(-1000, 1000))
ax.set_title(
    "A 1.2 µm foil hole: 500 Å at the centre, 1500 Å at the rim (support in grey)",
    fontsize=9,
)
fig.tight_layout()
save(fig, "micrograph_profiles-hole")

shutil.rmtree(workdir)
