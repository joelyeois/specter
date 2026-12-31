"""How crowded a specimen is, from its contrast with the empty space around it.

A tomogram's noise is the same inside and outside the specimen, so the variance
inside over the variance outside, less one, is the specimen's own signal in
units of the noise. In one narrow resolution band the reconstruction filter
multiplies both and cancels. Simulations of known crowding turn the number into
an amount of filler.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._tilt_images import SlabThickness, _fit_boxes, variance_profiles

__all__ = ["back_project", "filler_from_contrast", "specimen_contrast"]

#: Resolution band, in Angstrom, whose variance follows the crowding: finer than
#: vesicles and large complexes, coarser than what the noise hides.
_CROWDING_BAND_A = (200.0, 120.0)
#: Coarser band that finds the slab's faces when no fitted slab is given.
_FACE_BAND_A = (400.0, 80.0)
#: Slices this close to a face, in Angstrom, are neither inside nor outside.
_FACE_MARGIN_A = 60.0
#: A contrast above this share of a packed simulation's may be a packed
#: specimen's: the trials that give the scale and the curve scatter by about 10%.
_PACKED_MARGIN = 0.85


def back_project(
    stack: np.ndarray,
    angles_deg: np.ndarray,
    pixel_size: float,
    voxel_size: float,
    depth: float,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Weighted back-projection of an aligned tilt series about its y axis.

    Parameters
    ----------
    stack : np.ndarray
        ``(tilts, Y, X)``, square images with the tilt axis through the centre
        along y.
    angles_deg : np.ndarray
        One tilt angle per image.
    pixel_size, voxel_size : float
        Of the images, and of the reconstruction, Angstrom.
    depth : float
        Of the reconstruction along z, Angstrom.
    device : str, optional
        Where it is computed.

    Returns
    -------
    torch.Tensor
        ``(Z, Y, X)``. Linear in the images, with a plain ramp filter.
    """
    n = stack.shape[1]
    if stack.shape[2] != n:
        raise ValueError("back_project takes square images")
    half = min(round(n * pixel_size / voxel_size / 2), n // 2)
    m, nz = 2 * half, max(2, 2 * round(depth / voxel_size / 2))
    ramp = torch.fft.rfftfreq(m, voxel_size, device=device)
    # Pixel centres in grid_sample's coordinates, where the image spans [-1, 1].
    x = (torch.arange(m, device=device) - half) * 2.0 / m
    z = (torch.arange(nz, device=device) - nz // 2) * 2.0 / m
    rows = ((torch.arange(m, device=device) + 0.5) * 2.0 / m - 1.0)[None, :, None]
    volume = torch.zeros((nz, m, m), device=device)
    keep = slice(n // 2 - half, n // 2 + half)
    for image, angle in zip(stack, np.radians(angles_deg), strict=True):
        t = torch.as_tensor(np.asarray(image, dtype=np.float32), device=device)
        spectrum = torch.fft.fftshift(torch.fft.fft2(t / t.mean() - 1.0))[keep, keep]
        t = torch.fft.ifft2(torch.fft.ifftshift(spectrum)).real * (m / n) ** 2
        t = torch.fft.irfft(torch.fft.rfft(t, dim=1) * ramp, n=m, dim=1)
        u = x[None] * math.cos(angle) + z[:, None] * math.sin(angle) + 1.0 / m
        grid = torch.stack(
            [u[:, None].expand(nz, m, m), rows.expand(nz, m, m)], -1
        ).reshape(1, nz * m, m, 2)
        volume += torch.nn.functional.grid_sample(
            t[None, None], grid, align_corners=False
        )[0, 0].reshape(nz, m, m)
    return volume


def specimen_contrast(
    volume: np.ndarray | torch.Tensor,
    voxel_size: float,
    slab: SlabThickness | None = None,
    device: str = "cpu",
) -> float | None:
    """
    Variance inside the specimen over that of the empty space around it, less one.

    Parameters
    ----------
    volume : np.ndarray or torch.Tensor
        ``(Z, Y, X)``, a linear reconstruction (weighted back-projection) with
        empty space above and below the specimen. A denoised or iterative one
        has a different noise inside and outside, and gives another number.
    voxel_size : float
        Angstrom, 60 or finer.
    slab : SlabThickness, optional
        From `slab_thickness`, which gives the specimen's inclination. Without
        it the specimen is taken to lie flat.
    device : str, optional
        Where the slices are filtered.

    Returns
    -------
    float or None
        In the 200 to 120 Angstrom band, the median over 16 tiles of the field,
        so that a vesicle or a carbon edge in some of them does not set it.
        None when no specimen is found between empty slices.
    """
    nz, ny, nx = volume.shape
    faces, crowding = variance_profiles(
        volume, voxel_size, [_FACE_BAND_A, _CROWDING_BAND_A], device
    )
    g = faces.shape[1]
    tiles = [(i, j) for i in range(1, g - 1) for j in range(1, g - 1)]
    if slab is None:
        middle_tiles = np.median([faces[:, i, j] for i, j in tiles], axis=0)
        box = _fit_boxes(middle_tiles[:, None], voxel_size)[0]
        if box is None or box[2] <= 0:
            return None
        plane, half = ((box[0] + box[1]) / 2.0, 0.0, 0.0), (box[1] - box[0]) / 2.0
    else:
        plane = slab.plane
        half = slab.thickness / voxel_size / 2.0
        half /= math.cos(math.radians(slab.inclination))
    margin = _FACE_MARGIN_A / voxel_size
    edge = max(2, nz // 20)
    z = np.arange(nz) + 0.5
    whole = (z > edge) & (z < nz - edge)
    ratios = []
    for i, j in tiles:
        centre = (
            plane[0] + plane[1] * (i + 0.5) * ny / g + plane[2] * (j + 0.5) * nx / g
        )
        away = np.abs(z - centre)
        inside, outside = whole & (away < half - margin), whole & (away > half + margin)
        if inside.sum() >= 3 and outside.sum() >= 3:
            p = crowding[:, i, j]
            ratios.append(p[inside].mean() / p[outside].mean() - 1.0)
    return float(np.median(ratios)) if len(ratios) >= len(tiles) // 2 else None


def filler_from_contrast(
    contrast: float, reference: float, curve: list[tuple[float, float]], at: float
) -> float | None:
    """
    The filler fraction whose simulation would show a measured contrast.

    Defocus, dose, tilts and thickness scale the contrast of every filler
    alike, so one simulation under a tomogram's own conditions turns a curve
    simulated under others into its own.

    The contrast rises with the filler, and falls again as the molecules jam,
    because a full volume is more even than a half-full one. A contrast that a
    packed specimen also shows therefore does not give the filler.

    Parameters
    ----------
    contrast : float
        Of the recorded tomogram.
    reference : float
        Of a simulation of that tomogram holding the filler `at`.
    curve : list of tuple of float
        ``(filler, contrast)`` of simulations that differ in filler alone, one
        of them at the filler `at`. The largest filler is a packed specimen's.
    at : float
        The filler both have in common.

    Returns
    -------
    float or None
        Linear in contrast between the points of the curve, and never below
        the smallest filler simulated. None when a packed specimen would show
        the contrast as well.
    """
    fillers, contrasts = np.array(sorted(curve)).T
    scaled = contrast * float(contrasts[fillers == at][0]) / reference
    if scaled >= _PACKED_MARGIN * contrasts[-1]:
        return None
    # More filler shows more contrast here; noise between two trials can hide it.
    rising = np.maximum.accumulate(contrasts[:-1])
    return float(np.interp(scaled, rising, fillers[:-1]))
