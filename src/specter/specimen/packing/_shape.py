"""
Molecular footprints for protein packing.

A footprint is the set of voxels a molecule's atoms fill, and it is what
`._saturate.pack_saturated_3d` collides. CryoTomoSim [1]_ also collides the
molecule's own shape rather than a sphere around it.

References
----------
.. [1] Purnell, C., Heebner, J., Swulius, M. T., Hylton, R., Kabonick, S.,
   Grillo, M., Grigoryev, S., Heberle, F., Waxham, M. N., & Swulius, M. T.
   (2023). Rapid synthesis of cryo-ET data for training deep learning models.
   *bioRxiv*. https://doi.org/10.1101/2023.04.28.538636
   (CTS source: https://github.com/carsonpurnell/cryotomosim_CTS)
"""

from __future__ import annotations

import numpy as np
import torch


def build_species_mask(
    coordinates: torch.Tensor,
    voxel_size: float,
    gap: float = 0.0,
    atom_radius: float = 1.9,
) -> torch.Tensor:
    """
    Rasterize a molecule's atoms into a binary occupancy mask.

    Parameters
    ----------
    coordinates : torch.Tensor
        Atomic coordinates, shape (N, 3), in the molecule's own frame.
        `specter.pdb.PDB.coordinates` is already centered on the atom
        centroid -- the same origin `PotentialBuilder` builds its template
        about -- so pass it unmodified.
    voxel_size : float
        A per voxel. Use the same value the volume will be rendered at.
    gap : float, optional
        Extra clearance baked into the mask, A, so two placed instances end
        up at least this far apart. Default 0.0.

        **Quantized to `voxel_size`**, and there is no way around that: the
        mask lives on the voxel grid, so it can only grow in whole voxels.
        The effective clearance is ``round_up((atom_radius + gap) /
        voxel_size)`` voxels. At 6.8 A that makes gap=0 and gap=2
        *identical* (both under one voxel), while gap=5 costs a full 6.8 A
        shell in every direction -- measured on the 121-species CRYOETSIM
        filler set, gap=0 and gap=2 both reach volume fraction 0.197 and
        gap=5 drops to 0.138. Check what your gap actually rounds to before
        attributing a density difference to it.

        CryoTomoSim itself uses no gap at all: its overlap test is pure
        contact.

        Must be >= 0. Collision here is strictly hard: two placed instances
        never share a voxel. CryoTomoSim's own Otsu overlap test is softer
        (only each particle's core blocks a placement, so sparse outer
        shells interpenetrate), which is deliberately not reproduced --
        matching it was measured to need only ~2% overlap tolerance, and
        buying that density costs a single owner per voxel in the instance
        labels, which are picker ground truth.
    atom_radius : float, optional
        Van der Waals radius assigned to each atom, A. Default 1.9,
        matching CryoTomoSim's own average-organic-atom radius.

    Returns
    -------
    mask : torch.Tensor
        Boolean mask, shape (Z, Y, X), centered on the molecule origin.
        Odd-sized on every axis so the origin sits at the center voxel.
    """
    from scipy import ndimage

    coords = coordinates.detach().cpu().numpy().astype(np.float64)
    pad = atom_radius + gap
    # Size the box for the atoms plus the outward growth, never less: a
    # nonsensical negative pad must still not clip atoms near the edge. The
    # +voxel_size keeps a background voxel of margin on every side, which
    # the distance transform below needs something to measure against.
    half_extent = np.abs(coords).max(axis=0) + max(pad, 0.0) + voxel_size
    n_half = np.ceil(half_extent / voxel_size).astype(int)
    shape = 2 * n_half + 1  # odd -> origin is the center voxel

    idx = np.round(coords[:, [2, 1, 0]] / voxel_size).astype(int) + n_half[::-1]
    inside = np.all((idx >= 0) & (idx < shape[::-1]), axis=1)
    idx = idx[inside]

    mask = np.zeros(tuple(shape[::-1]), dtype=bool)
    mask[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    # Grow by the atom's own radius plus the requested gap, thresholding a
    # distance transform at the true radius in ANGSTROM rather than dilating
    # by ceil(pad / voxel_size) whole voxels. That does NOT make the result
    # sub-voxel accurate -- the mask is on the voxel grid, so it can only
    # grow in whole voxels either way (see `gap`'s own docstring). What it
    # buys is growing by the RIGHT number of voxels: ceil() rounds 1.9 A up
    # to a full 6.8 A voxel and 6.9 A up to two, a 2.7x volume
    # over-dilation for a 70 A protein that destroys achievable density.
    if pad > 0:
        dist = ndimage.distance_transform_edt(~mask) * voxel_size
        mask = dist <= pad

    return torch.from_numpy(np.ascontiguousarray(mask))


def cube_mask(mask: torch.Tensor, margin: int = 0) -> torch.Tensor:
    """
    Pad a footprint to the odd cube that holds it in every orientation.

    `rotate_volume` keeps the box of what it rotates, so a long molecule turned
    inside its own tight box loses its ends.

    Parameters
    ----------
    mask : torch.Tensor
        Boolean, odd-sized, centred on the molecule origin.
    margin : int, optional
        Extra voxels on every side. Default 0.

    Returns
    -------
    torch.Tensor
        Boolean cube, centred on the molecule origin.
    """
    centre = torch.tensor([s // 2 for s in mask.shape])
    idx = torch.nonzero(mask.cpu()) - centre
    reach = float(idx.double().norm(dim=1).max()) if len(idx) else 0.0
    half = int(np.ceil(reach)) + 1 + margin
    out = torch.zeros((2 * half + 1,) * 3, dtype=torch.bool)
    out[tuple((idx + half).T)] = True
    return out


def _placement_positions(
    anchors_zyx: np.ndarray,
    origin_offsets_zyx: np.ndarray,
    canvas_shape: tuple[int, ...],
    canvas_voxel_size: float,
    pool_factor: int,
) -> np.ndarray:
    """
    Physical position of each accepted placement's molecule origin.

    The canvas a copy is rendered into maps voxel ``k`` to ``(k - n // 2) *
    voxel`` per axis (`~specter.arrays.clip_insert_bounds`,
    `~specter.arrays.insert_particles_into_micrograph`), and packing voxel
    ``j`` covers fine voxels ``[j * pool_factor, (j + 1) * pool_factor)`` of
    it. So the origin of a footprint anchored at packing voxel ``c`` is on
    fine voxel ``c * pool_factor + offset``, and its position is that
    voxel's. Every position is therefore a whole render voxel, and the copy
    is stamped exactly where its footprint was tested, on even and odd grids
    alike and at any `pool_factor`.

    Parameters
    ----------
    anchors_zyx : np.ndarray
        Packing-grid voxel each footprint's anchor was placed on, shape
        (M, 3), (z, y, x).
    origin_offsets_zyx : np.ndarray
        Each copy's origin, from its anchor's first render voxel, shape
        (M, 3), (z, y, x), in render voxels.
    canvas_shape : tuple of int
        (Z, Y, X) of the render grid.
    canvas_voxel_size : float
        Render voxel size, A.
    pool_factor : int
        Packing voxels per render voxel, per axis.

    Returns
    -------
    np.ndarray
        Positions (x, y, z), A, shape (M, 3).
    """
    fine = anchors_zyx * pool_factor + origin_offsets_zyx
    centre = np.array(canvas_shape, dtype=np.int64) // 2
    return np.ascontiguousarray(((fine - centre) * canvas_voxel_size)[:, ::-1])
