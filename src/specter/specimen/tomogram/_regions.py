"""
Classify a rasterized membrane density volume into disjoint spatial regions
-- shell (the bilayer material itself), lumen (enclosed interior, e.g. a
vesicle's inside), and cytosol (exterior, reachable from the volume
boundary) -- so that downstream placement can restrict a protein species to
the region its biology dictates (see module docstring of
:mod:`.generator`).

Two classifications are offered. Given the membranes' own interior (each
`MembraneGenerator` knows which voxels lie inside its solid, ``phi < 0``),
lumen is that interior minus the shell. This is what a tomogram build uses:
an organelle cut by a volume face still has an inside, and only a membrane
generator can say where it is. Without it, the classifier falls back to
topology: it labels the shell's connected complement with
:func:`cc3d.connected_components` (full 26-connectivity, so voxelization/
thresholding noise doesn't fracture a single open region into spurious
pieces) and calls whichever labeled component(s) touch the volume's own
boundary faces "cytosol". That reading calls a cut organelle's interior
cytosol, and any pocket enclosed by shell (between two touching membranes,
or under the carbon film) lumen.

`cc3d` (``connected-components-3d``) rather than :func:`scipy.ndimage.label`:
the two return the same partition, but scipy's labeller is generic over
N dimensions and structuring elements, while cc3d is a fixed-connectivity
3-D decision-tree scan. Measured on this classifier's own input, a
300x900x900 shell mask, 3.28 s against 0.62 s, and in a real build at 2 A
(a 750x3000x3000 box) 2m 39s against 43 s -- the single largest phase of
that build. Both are single-threaded; neither uses the GPU.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import cc3d
import numpy as np
import torch


def _shell_bounding_box(
    shell_mask: torch.Tensor,
) -> tuple[int, int, int, int, int, int] | None:
    """
    Half-open ``(z0, z1, y0, y1, x0, x1)`` bounds of the True voxels, or
    None when there are none.

    Reduced in two full passes rather than six, and never via
    ``nonzero()``, which would materialize one int64 index per shell voxel.

    Parameters
    ----------
    shell_mask : torch.Tensor
        Boolean volume, shape ``(Z, Y, X)``.

    Returns
    -------
    tuple of int or None
        Bounds suitable for slicing, or None if `shell_mask` is all False.
    """
    zy = shell_mask.any(dim=2)
    z_any = zy.any(dim=1)
    y_any = zy.any(dim=0)
    x_any = shell_mask.any(dim=1).any(dim=0)
    if not bool(z_any.any()):
        return None

    def _span(flags: torch.Tensor) -> tuple[int, int]:
        idx = torch.nonzero(flags, as_tuple=False).flatten()
        return int(idx[0]), int(idx[-1]) + 1

    z0, z1 = _span(z_any)
    y0, y1 = _span(y_any)
    x0, x1 = _span(x_any)
    return z0, z1, y0, y1, x0, x1


def classify_membrane_regions(
    density: torch.Tensor,
    density_threshold: float | None = None,
    interior: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Split a rasterized membrane density volume into shell/lumen/cytosol
    boolean masks.

    Parameters
    ----------
    density : torch.Tensor
        Rasterized membrane density, shape ``(Z, Y, X)`` -- e.g.
        ``MembraneGenerator.volume`` after ``generate()``. Must be on the
        same voxel grid as whatever will be packed against these masks.
    density_threshold : float, optional
        Density value above which a voxel counts as membrane shell
        material. Default ``0.05 * density.max()`` -- a small fraction of
        the bilayer's own peak potential, matching the relative-threshold
        convention used elsewhere for binarizing a rendered density (see
        ``tomogram/_helpers.py``'s ``_INSTANCE_LABEL_REL_THRESHOLD``). If
        ``density`` is all zero (no membrane present), every voxel is
        classified as cytosol.
    interior : torch.Tensor, optional
        Boolean mask of the voxels inside any membrane's solid, shaped like
        `density`, as `MembraneGenerator.interior` gives it. When given,
        lumen is that interior minus the shell and cytosol is the rest, so
        an organelle cut by a volume face keeps its lumen. Default None
        classifies topologically: non-shell space that reaches the volume's
        faces is cytosol and every enclosed pocket is lumen.

    Returns
    -------
    dict of str to torch.Tensor
        ``{"shell": ..., "lumen": ..., "cytosol": ...}``, each a boolean
        tensor shaped like `density`. The three masks partition the full
        volume (every voxel belongs to exactly one).
    """
    if density_threshold is None:
        peak = float(density.max())
        density_threshold = 0.05 * peak if peak > 0 else 0.0

    shell_mask = density > density_threshold
    non_shell = ~shell_mask
    if interior is not None:
        lumen = interior.to(non_shell.device) & non_shell
        return {"shell": shell_mask, "lumen": lumen, "cytosol": non_shell & ~lumen}

    # Label the shell's own BOUNDING BOX, not the whole volume. Outside
    # that box there is no shell by construction, so the space out there is
    # a single connected shell-free region that reaches the volume's own
    # faces -- cytosol, decided by geometry with no labelling at all.
    # Inside the box, a component touching the box surface joins that
    # exterior (or, where the box sits flush against the volume, touches
    # the volume boundary itself) and is cytosol; one that does not is
    # sealed off by shell and is lumen. Identical answers, over as few
    # voxels as the shell actually spans.
    #
    # The box comes from the SHELL, never from a membrane's own geometry,
    # which is what keeps this exact for the density this is really handed:
    # `generator.py` stamps the carbon film in before the membrane phase,
    # so `density` is carbon plus membranes and `shell_mask` is not
    # membrane-only. Anything else above the threshold simply grows the
    # box, trading the speedup away rather than the correctness -- a full-
    # volume shell degenerates to exactly the previous behaviour.
    #
    # Worth it because the labeller is single-threaded union-find over
    # 26-connectivity and its output is 4 bytes/voxel: at the 2 A production
    # grid (750x3000x3000) scipy's took 12.8 min and a 27 GB label array,
    # against a 500-cube vesicle occupying 1.9% of that box.
    bbox = _shell_bounding_box(shell_mask)
    if bbox is None:
        # No shell anywhere: every voxel is reachable from outside.
        return {
            "shell": shell_mask,
            "lumen": torch.zeros_like(non_shell),
            "cytosol": non_shell,
        }
    z0, z1, y0, y1, x0, x1 = bbox
    non_shell_sub = non_shell[z0:z1, y0:y1, x0:x1]

    # Labels are dense 1..N with 0 for the (shell) background, exactly as
    # ndimage.label's were, so the boundary lookup below is unchanged. uint32
    # rather than the default uint64: half the label array (13.5 GB at 2 A)
    # and no box this classifier sees has 4 billion components.
    labeled, n_features = cc3d.connected_components(
        np.ascontiguousarray(non_shell_sub.cpu().numpy()),
        connectivity=26,
        out_dtype=np.uint32,
        return_N=True,
    )

    # np.unique per face rather than a Python `for v in face.ravel()`: the
    # six faces are O(box^2) elements, so the generator ran ~8.6M Python
    # iterations at a 300x1200x1200 box (0.50 s) and ~54M at 500x2000x2000
    # (1.47 s), while the sort-based reduction stays flat (~0.05 s at both).
    # The same set of labels, by construction.
    boundary_labels: set[int] = set()
    if n_features > 0:
        for face in (
            labeled[0, :, :],
            labeled[-1, :, :],
            labeled[:, 0, :],
            labeled[:, -1, :],
            labeled[:, :, 0],
            labeled[:, :, -1],
        ):
            present = np.unique(face)
            boundary_labels.update(present[present > 0].tolist())

    # Resolved as a lookup on the CPU-side label array, NOT as
    # `torch.isin(labeled_t, boundary_label_t)` on the device.
    #
    # `torch.isin` has no sorted fast path at these sizes and materializes
    # `elements.unsqueeze(-1) == test_elements` -- a bool tensor of shape
    # (n_voxels, n_boundary_labels). Measured at 65.1 bytes per voxel for
    # 63 boundary labels, so a 300x1200x1200 tomogram asked CUDA for
    # 25.35 GiB to answer a per-voxel membership test, and OOM'd. The
    # factor is the label COUNT, which the membrane geometry decides, so
    # this fired on some random draws and not others -- `configs/
    # tomogram.toml` unseeded reproduced it, seed 11 did not. (Above
    # roughly 128 test values torch.isin switches to a sort-based path and
    # the blowup disappears, which is why only moderate label counts hurt.)
    #
    # Labels are dense integers 0..n_features, so a boolean lookup indexed
    # by label answers it in one gather. Doing that
    # in numpy also drops the int32 label volume's device transfer, which
    # existed only to feed the isin: 0.40 GiB of device memory total here,
    # against 25.35 + 1.73 GiB before.
    # Everything outside the shell's bounding box is cytosol (see above),
    # so start from that and overwrite only the box the labelling covered.
    cytosol_mask = torch.ones_like(non_shell)
    if boundary_labels:
        is_boundary = np.zeros(n_features + 1, dtype=bool)
        is_boundary[np.fromiter(boundary_labels, dtype=np.int64)] = True
        cytosol_sub = non_shell_sub & torch.from_numpy(is_boundary[labeled]).to(
            density.device
        )
    else:
        cytosol_sub = torch.zeros_like(non_shell_sub)
    cytosol_mask[z0:z1, y0:y1, x0:x1] = cytosol_sub
    lumen_mask = non_shell & ~cytosol_mask

    return {"shell": shell_mask, "lumen": lumen_mask, "cytosol": cytosol_mask}


#: Region code per voxel in `RegionMap.codes`, and in the ``_regions.mrc``
#: segmentation `specter build tomogram` writes (which adds 3 for the
#: carbon film's share of the shell).
REGION_CODES: dict[str, int] = {"cytosol": 0, "shell": 1, "lumen": 2}

# Voxels classified per slab in `classify_membrane_region_map`, so its bool
# temporaries stay a small fraction of the volume.
_CLASSIFY_SLAB_VOXELS = 1 << 26


class RegionMap(Mapping[str, torch.Tensor]):
    """
    Shell/lumen/cytosol partition of a volume, stored as one code per voxel.

    Reads as the ``{"shell", "lumen", "cytosol"}`` dict of boolean masks
    that `classify_membrane_regions` returns, but holds a single uint8
    volume of `REGION_CODES` instead of three bool ones: 6.3 GiB rather than
    19 GiB at the 2 A production grid (750x3000x3000). Each lookup builds a
    fresh mask, which the caller owns and may modify in place.

    Parameters
    ----------
    codes : torch.Tensor
        uint8 volume of `REGION_CODES` values, shape ``(Z, Y, X)``.
    """

    def __init__(self, codes: torch.Tensor) -> None:
        self.codes = codes

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.codes == REGION_CODES[name]

    def __iter__(self) -> Iterator[str]:
        return iter(("shell", "lumen", "cytosol"))

    def __len__(self) -> int:
        return 3


def classify_membrane_region_map(
    density: torch.Tensor,
    density_threshold: float,
    interior: torch.Tensor | None = None,
) -> RegionMap:
    """
    Classify `density` as `classify_membrane_regions` does given `interior`,
    into a `RegionMap`.

    Shell is ``density > density_threshold``, lumen is `interior` minus the
    shell, and cytosol is the rest: voxel for voxel the masks that
    `classify_membrane_regions` returns for the same `interior` (None meaning
    no lumen). Built a z-slab at a time, so no volume-sized bool is
    allocated on the way.

    Parameters
    ----------
    density : torch.Tensor
        Rasterized density, shape ``(Z, Y, X)``.
    density_threshold : float
        Density above which a voxel is shell.
    interior : torch.Tensor, optional
        Boolean mask of the voxels inside any membrane's solid, shaped like
        `density`. Default None: no lumen.

    Returns
    -------
    RegionMap
        The partition, its codes on `density`'s device.
    """
    codes = torch.zeros(density.shape, dtype=torch.uint8, device=density.device)
    plane = max(1, density.shape[1] * density.shape[2])
    slab_z = max(1, _CLASSIFY_SLAB_VOXELS // plane)
    for z0 in range(0, density.shape[0], slab_z):
        z1 = z0 + slab_z
        shell = density[z0:z1] > density_threshold
        out = codes[z0:z1]
        out.masked_fill_(shell, REGION_CODES["shell"])
        if interior is not None:
            lumen = interior[z0:z1].to(density.device) & ~shell
            out.masked_fill_(lumen, REGION_CODES["lumen"])
    return RegionMap(codes)
