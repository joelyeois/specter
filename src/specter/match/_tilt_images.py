"""What a tilt series records about itself: its dose, its losses and its thickness.

Everything here is measured from the images, their ``.mdoc`` and, for the
thickness, a reconstruction. Nothing is fitted to a simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

__all__ = [
    "LossLaw",
    "Mdoc",
    "SlabThickness",
    "detected_dose_from_noise",
    "fit_loss_law",
    "mean_counts",
    "read_defocus",
    "read_mdoc",
    "slab_thickness",
    "variance_profiles",
]

#: Resolution band, in Angstrom, whose variance marks the specimen in z.
_SLAB_BAND_A = (400.0, 80.0)
#: Tiles per side of the field over which the slab's faces are found.
_SLAB_TILES = 6
#: What a tile's box fit must reach to count: the variance inside over that
#: outside, and the share of the profile's spread the box explains.
_SLAB_STEP = 1.12
_SLAB_EXPLAINED = 0.5
#: Bands, as fractions of Nyquist, that read the noise and test its flatness.
_NOISE_BAND = (0.65, 0.90)
_FLATNESS_BAND = (0.45, 0.65)


@dataclass
class Mdoc:
    """A SerialEM ``.mdoc``: the header's keys and one dict of keys per image."""

    header: dict[str, str] = field(default_factory=dict)
    images: list[dict[str, str]] = field(default_factory=list)

    def floats(self, key: str) -> list[float] | None:
        """`key` of every image as floats, or None unless every image has it."""
        try:
            return [float(image[key]) for image in self.images] or None
        except (KeyError, ValueError):
            return None

    def value(self, key: str) -> float | None:
        """`key` from the header, else the median over the images, else None."""
        try:
            return float(self.header[key])
        except (KeyError, ValueError):
            values = self.floats(key)
            return None if values is None else float(np.median(values))


def read_mdoc(path: str) -> Mdoc:
    """
    Read a SerialEM ``.mdoc``.

    Parameters
    ----------
    path : str
        The file. Its images are kept in the order they are listed.

    Returns
    -------
    Mdoc
    """
    mdoc = Mdoc()
    section = mdoc.header
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("[ZValue") or line.startswith("[FrameSet"):
                section = {}
                mdoc.images.append(section)
            elif "=" in line and not line.startswith("["):
                key, value = line.split("=", 1)
                section[key.strip()] = value.strip()
    return mdoc


def read_defocus(path: str) -> np.ndarray:
    """
    Read the defocus a CTF fit gave each tilt.

    Parameters
    ----------
    path : str
        An AreTomo3 ``_CTF.txt`` or CTFFIND ``.txt`` (two defoci in Å), or an
        IMOD ``.defocus`` (one or two in nm).

    Returns
    -------
    np.ndarray
        Mean defocus of each tilt, Å, positive underfocus.

    Raises
    ------
    ValueError
        If the file holds no row of defoci.
    """
    with open(path) as fh:
        rows = [line.split() for line in fh if line.strip() and line[0] != "#"]
    values = []
    if path.endswith(".defocus"):
        for row in rows:
            # Version 3 files open with a flag row whose defocus is absent or 0,
            # and end the first data row with the version number.
            if len(row) < 5 or float(row[4]) == 0.0:
                continue
            two = len(row) >= 7
            pair = [float(row[4]), float(row[5])] if two else [float(row[4])]
            values.append(10.0 * float(np.mean(pair)))
    else:
        values = [(float(r[1]) + float(r[2])) / 2.0 for r in rows if len(r) >= 3]
    if not values:
        raise ValueError(f"{path} holds no defocus values")
    return np.abs(np.array(values))


def mean_counts(image: np.ndarray, border: float = 0.1) -> float:
    """
    Median over tiles of an image's mean, leaving out a border.

    Parameters
    ----------
    image : np.ndarray
        One tilt image, ``(Y, X)``.
    border : float, optional
        Fraction of each side left out: alignment and shutter edges.

    Returns
    -------
    float
    """
    ny, nx = image.shape
    by, bx = int(border * ny), int(border * nx)
    inner = np.asarray(image[by : ny - by, bx : nx - bx], dtype=np.float64)
    ty, tx = max(1, inner.shape[0] // 8), max(1, inner.shape[1] // 8)
    tiles = inner[: inner.shape[0] // ty * ty, : inner.shape[1] // tx * tx]
    tiles = tiles.reshape(tiles.shape[0] // ty, ty, tiles.shape[1] // tx, tx)
    return float(np.median(tiles.mean((1, 3))))


def detected_dose_from_noise(
    image: np.ndarray, pixel_size: float, tile: int = 256
) -> tuple[float, float]:
    """
    Electrons detected per square Angstrom, from an image's own shot noise.

    Counted electrons are Poisson distributed, so the noise power of an image
    divided by its mean is one over the electrons per pixel, whatever the
    image's units. It is read near Nyquist, where a specimen contributes
    little.

    Parameters
    ----------
    image : np.ndarray
        One tilt image, ``(Y, X)``: an unweighted sum of counted frames,
        neither binned nor filtered nor resampled.
    pixel_size : float
        Its pixel size in Angstrom.
    tile : int, optional
        Side of the tiles the spectrum is averaged over.

    Returns
    -------
    dose : float
        Detected electrons per square Angstrom.
    flatness : float
        Noise power in the band read, over that in the band below it. One for
        shot noise. An image that was filtered, interpolated or binned, or a
        detector with a falling response, reads lower, and its dose too high.
    """
    ny, nx = image.shape
    tile = min(tile, ny, nx)
    window = np.hanning(tile)[:, None] * np.hanning(tile)[None, :]
    freq = np.fft.fftfreq(tile) / 0.5
    radius = np.hypot(freq[:, None], freq[None, :])
    masks = [(radius > lo) & (radius < hi) for lo, hi in (_NOISE_BAND, _FLATNESS_BAND)]
    by, bx = (ny // 6 if ny >= 3 * tile else 0), (nx // 6 if nx >= 3 * tile else 0)
    powers = []
    for y in range(by, ny - by - tile + 1, tile // 2):
        for x in range(bx, nx - bx - tile + 1, tile // 2):
            patch = np.asarray(image[y : y + tile, x : x + tile], dtype=np.float64)
            mean = patch.mean()
            if mean <= 0:
                continue
            power = np.abs(np.fft.fft2((patch / mean - 1.0) * window)) ** 2
            powers.append([power[m].mean() / (window**2).sum() for m in masks])
    if not powers:
        return math.nan, math.nan
    noise, below = np.median(powers, axis=0)
    return float(1.0 / (noise * pixel_size**2)), float(noise / below)


@dataclass
class LossLaw:
    """``counts = unattenuated * exp(-path / cos(tilt - offset))``.

    `path` is the specimen's thickness over its attenuation length, `offset`
    the tilt at which the slab lies flat (degrees), `residual` the scatter of
    the logarithm about the law.
    """

    unattenuated: float
    path: float
    offset: float
    residual: float


def fit_loss_law(angles_deg: np.ndarray, counts: np.ndarray) -> LossLaw:
    """
    Fit how a slab's transmitted counts fall with tilt.

    Parameters
    ----------
    angles_deg, counts : np.ndarray
        One value per tilt; every count positive.

    Returns
    -------
    LossLaw
        Of everything that absorbs along the beam, not the lamella alone.
    """
    from scipy.optimize import least_squares

    theta = np.radians(np.asarray(angles_deg, dtype=np.float64))
    logs = np.log(np.asarray(counts, dtype=np.float64))

    def law(p: np.ndarray) -> np.ndarray:
        return p[0] - p[1] / np.cos(theta - np.radians(p[2]))

    def error(p: np.ndarray) -> np.ndarray:
        # The offset is weakly determined by a short range; hold it near zero.
        return np.append((law(p) - logs) / 0.03, p[2] / 10.0)

    top = float(logs.max())
    fit = least_squares(
        error,
        [top + 0.5, 0.5, 0.0],
        loss="soft_l1",
        bounds=([top - 1.0, 0.0, -25.0], [top + 5.0, 5.0, 25.0]),
    )
    return LossLaw(
        unattenuated=float(np.exp(fit.x[0])),
        path=float(fit.x[1]),
        offset=float(fit.x[2]),
        residual=float((law(fit.x) - logs).std()),
    )


@dataclass
class SlabThickness:
    """A slab's thickness along its normal, with its quartiles over the field
    (Angstrom), and its inclination to the reconstruction's xy plane (degrees).

    `plane` holds the slab's middle as ``z = plane[0] + plane[1] * y + plane[2]
    * x``, in voxels.
    """

    thickness: float
    low: float
    high: float
    inclination: float
    plane: tuple[float, float, float] = (0.0, 0.0, 0.0)


def variance_profiles(
    volume: np.ndarray | torch.Tensor,
    voxel_size: float,
    bands: list[tuple[float, float]],
    device: str = "cpu",
) -> np.ndarray:
    """
    Variance of each slice, by resolution band and by tile of the field.

    Parameters
    ----------
    volume : np.ndarray or torch.Tensor
        ``(Z, Y, X)``. May be a memory map: it is read a slice at a time.
    voxel_size : float
        Angstrom.
    bands : list of tuple of float
        Coarsest and finest resolution of each band, Angstrom.
    device : str, optional
        Where the slices are filtered.

    Returns
    -------
    np.ndarray
        ``(bands, Z, tiles, tiles)``.
    """
    nz, ny, nx = volume.shape
    g = _SLAB_TILES
    fy = torch.fft.fftfreq(ny, voxel_size, device=device)[:, None]
    fx = torch.fft.rfftfreq(nx, voxel_size, device=device)[None]
    k = torch.hypot(fy, fx)
    masks = [((k > 1.0 / a) & (k < 1.0 / b)).float() for a, b in bands]
    profiles = np.zeros((len(bands), nz, g, g))
    for z in range(nz):
        plane = volume[z]
        if not isinstance(plane, torch.Tensor):
            plane = torch.as_tensor(np.nan_to_num(np.asarray(plane, dtype=np.float32)))
        spectrum = torch.fft.rfft2(plane.to(device))
        for i, mask in enumerate(masks):
            power = torch.fft.irfft2(spectrum * mask, s=(ny, nx)).square()
            power = power[: ny // g * g, : nx // g * g]
            power = power.reshape(g, ny // g, g, nx // g).mean((1, 3))
            profiles[i, z] = power.cpu().numpy()
    return profiles


def _fit_boxes(
    profile: np.ndarray, voxel_size: float
) -> list[tuple[int, int, float, float] | None]:
    """
    The box that best explains each column of ``(Z, columns)`` variances.

    Returns its first and one-past-last slice, its height as a logarithm and
    the share of the column's spread it explains. None where the volume is too
    shallow to hold a box between empty slices.
    """
    from scipy.ndimage import gaussian_filter1d

    nz = len(profile)
    edge = max(2, nz // 20)  # a reconstruction's outermost slices are often blank
    smooth = gaussian_filter1d(profile, 1.5, axis=0)[edge : nz - edge]
    logs = np.log(np.maximum(smooth, 1e-30))
    n = len(logs)
    empty = max(3, round(100.0 / voxel_size))  # slices needed outside each face
    first, last = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    width = last - first
    allowed = (first >= empty) & (last <= n - empty) & (width * voxel_size >= 200.0)
    if not allowed.any():
        return [None] * profile.shape[1]
    width = np.clip(width, 1, n - 1)
    # Some reconstructions hold less noise just outside the specimen than far
    # from it. Raised to the level of the outermost slices, it is one level.
    end = max(3, n // 20)
    logs = np.maximum(logs, np.minimum(logs[:end].mean(0), logs[-end:].mean(0)))
    boxes: list[tuple[int, int, float, float] | None] = []
    for p in logs.T:
        total = np.concatenate([[0.0], np.cumsum(p)])
        within = total[last] - total[first]
        step = within / width - (total[-1] - within) / (n - width)
        # The sum of squares that a box from `first` to `last` explains.
        explained = np.where(
            allowed & (step > 0), step**2 * width * (n - width) / n, 0.0
        )
        lo, hi = np.unravel_index(int(explained.argmax()), explained.shape)
        spread = max(float(((p - p.mean()) ** 2).sum()), 1e-30)
        boxes.append(
            (
                int(lo) + edge,
                int(hi) + edge,
                float(step[lo, hi]),
                float(explained[lo, hi]) / spread,
            )
        )
    return boxes


def slab_thickness(
    volume: np.ndarray, voxel_size: float, device: str = "cpu"
) -> SlabThickness | None:
    """
    Thickness of the specimen in a reconstruction, from its own contrast.

    The specimen has structure at 400 to 80 A and the vacuum around it has
    noise alone, so the variance of that band against z is a step up and a
    step down. A box (one level inside, one outside) is fitted to its
    logarithm in each of 16 tiles, a plane through the boxes' middles gives
    the slab's inclination, and the thickness is their median width along its
    normal. The whole profile sets the box, so neither a bright layer at one
    surface nor a quiet layer inside is taken for the slab.

    Parameters
    ----------
    volume : np.ndarray
        ``(Z, Y, X)``, reconstructed with empty space above and below the
        specimen. May be a memory map: it is read a slice at a time.
    voxel_size : float
        Angstrom.
    device : str, optional
        Where the slices are filtered.

    Returns
    -------
    SlabThickness or None
        None when fewer than half the tiles show a slab inside empty space,
        or when the tiles' quartiles differ by more than half the thickness.
    """
    _, ny, nx = volume.shape
    g = _SLAB_TILES
    profile = variance_profiles(volume, voxel_size, [_SLAB_BAND_A], device)[0]
    boxes = _fit_boxes(profile.reshape(len(profile), -1), voxel_size)
    faces = []
    for i in range(1, g - 1):
        for j in range(1, g - 1):
            box = boxes[i * g + j]
            if box and box[2] >= math.log(_SLAB_STEP) and box[3] > _SLAB_EXPLAINED:
                faces.append(((i + 0.5) * ny / g, (j + 0.5) * nx / g, box[0], box[1]))
    if len(faces) < (g - 2) ** 2 // 2:
        return None
    f = np.array(faces, dtype=np.float64)
    design = np.column_stack([np.ones(len(f)), f[:, 0], f[:, 1]])
    middle = (f[:, 2] + f[:, 3]) / 2.0
    plane_fit = np.linalg.lstsq(design, middle, rcond=None)[0]
    off = np.abs(middle - design @ plane_fit)
    keep = off <= 2.5 * max(1.48 * float(np.median(off)), 2.0)
    if keep.sum() >= 4:
        plane_fit = np.linalg.lstsq(design[keep], middle[keep], rcond=None)[0]
    cosine = 1.0 / math.sqrt(1.0 + plane_fit[1] ** 2 + plane_fit[2] ** 2)
    depth = (f[:, 3] - f[:, 2]) * voxel_size * cosine
    low, thickness, high = (float(q) for q in np.percentile(depth, [25, 50, 75]))
    if high - low > 0.5 * thickness:
        return None
    return SlabThickness(
        thickness=thickness,
        low=low,
        high=high,
        inclination=math.degrees(math.acos(cosine)),
        plane=(float(plane_fit[0]), float(plane_fit[1]), float(plane_fit[2])),
    )
