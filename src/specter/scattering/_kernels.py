"""
The pieces of the propagation physics both scattering classes share.
"""

from __future__ import annotations

import torch

import functools

from ..arrays._resample import (
    _nyquist_weights,
    fourier_crop_xy,
    fourier_upsample_xy,
    pad_spectrum_xy,
)
from ..potential import apply_amplitude_contrast

# Number of z-slices Scattering.multislice reads from the volume at a time,
# and the most whose transmission functions are formed together; chunks are
# aligned to z = 0, so a streamed volume is transmitted in the same groups as
# a whole one. How many of a chunk's slices share one call is
# `transmission_group`, set by the slice's size. Purely a performance knob,
# deliberately not exposed as a constructor argument.
#
# 8 was the knee of the measured curve when every chunk was formed whole:
# going 1 -> 8 was worth 16-60% (box 64-256, batch 1-16), 8 -> 64 <= 11%,
# while forward peak memory grew linearly in it. Measured on an L40.
_MULTISLICE_SLICE_CHUNK = 8


#: Complex elements per z-chunk of the single-scatter slice sums
#: (:meth:`Scattering._fourier_slice_sum`): 2**23 is 64 MB of complex64, ten
#: slices of a 512-box at batch 3. Measured on an L40 at that size, rytov
#: forward + backward: 51 ms at 2**23, 89 ms at 2**25 and 2**27, 141 ms
#: unchunked -- a chunk that fits the L2 cache wins outright, since every
#: pass here is memory-bound.
_SLICE_SUM_CHUNK_ELEMENTS = 2**23


def fine_grid_potential(v: torch.Tensor, factor: int, alpha: float) -> torch.Tensor:
    """
    Slices of potential on the multislice grid, amplitude contrast applied.

    The interpolation is linear, so it commutes with the amplitude-contrast
    factor ``1 + i alpha``. A real `v` is therefore interpolated first,
    through its half spectrum, and takes the factor on the fine grid; a
    complex (absorptive) `v` carries no factor and goes through the full
    transform.

    Parameters
    ----------
    v : torch.Tensor
        Potential ``(..., Y, X)``, real or already complex (absorptive).
    factor : int
        The multislice ``oversample``.
    alpha : float
        Amplitude-contrast fraction; ignored for a complex `v`.

    Returns
    -------
    torch.Tensor
        ``(..., factor * Y, factor * X)``, complex unless `v` is real and
        `alpha` is zero.

    Notes
    -----
    The real transforms round differently for different batch sizes (MKL and
    cuFFT both), by about 1e-6 of the exit wave. A stack is therefore
    independent of its batching to float rounding, not bit for bit.
    """
    if v.is_complex():
        return fourier_upsample_xy(v, factor)
    fine = fourier_upsample_xy(v, factor, half_spectrum=True)
    return apply_amplitude_contrast(fine, alpha=alpha)


#: Bytes of fine-grid slices whose transmission functions
#: :meth:`Scattering.multislice_stream` forms together (one batched inverse
#: FFT and exponential), at least one slice and at most
#: ``_MULTISLICE_SLICE_CHUNK``. A group that fits the L2 cache (48 MB on an
#: L40) is formed and consumed before it is evicted; a 2048^2 complex64
#: slice is 32 MB, so it goes alone, while small grids still share a launch.
#: Measured on an L40, twin geometry (1024^2 coarse, oversample 2): one slice
#: per group 0.53 ms/slice against 0.85 for eight; at a 256^2 fine grid one
#: slice per group is launch-bound, 0.14 against 0.07 ms/slice for eight.
_TRANSMISSION_GROUP_BYTES = 2**25


def transmission_group(fine_nxy: int, batch: int) -> int:
    """Slices per :func:`transmission` call on a ``fine_nxy`` grid; see ``_TRANSMISSION_GROUP_BYTES``."""
    slice_bytes = 8 * batch * fine_nxy * fine_nxy
    return max(
        1, min(_MULTISLICE_SLICE_CHUNK, _TRANSMISSION_GROUP_BYTES // slice_bytes)
    )


@functools.lru_cache(maxsize=16)
def _transmission_weights(
    n: int, factor: int, exponent: complex, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Nyquist-shared resampling weights times ``factor**2`` and the complex `exponent` scalar."""
    w = _nyquist_weights(n, n, 1.0, device, torch.float64).to(torch.complex128)
    return (w * (factor**2) * exponent).to(dtype)


def transmission(
    v: torch.Tensor,
    factor: int,
    scale: float,
    alpha: float,
    *,
    scratch: dict[tuple[object, ...], torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    The transmission function ``exp(i scale c v)`` on the fine multislice grid.

    `v` is resampled onto a grid `factor` times finer before the
    exponential (:func:`fine_grid_potential`), and ``c`` is
    :func:`absorption_factor`: ``sqrt(1 - alpha^2) + i alpha`` for a real
    `v`, 1 for a complex (absorptive) one. Every scalar -- ``c``, ``i
    scale`` and the resampling's ``factor**2`` -- is folded into the spectral
    weights, so the fine grid is touched by one inverse FFT and one
    in-place exponential and nothing else. It equals
    ``torch.exp(1j * scale * fine_grid_potential(v, factor, alpha))`` to
    float rounding (about 3e-6 of the exit wave over 1709 slices, below the
    run-to-run spread of the GPU forward model).

    Parameters
    ----------
    v : torch.Tensor
        Potential ``(..., n, n)`` on the volume's grid, real or complex.
    factor : int
        The multislice ``oversample``.
    scale : float
        ``sigma * dz``, the interaction parameter times the slice thickness.
    alpha : float
        Amplitude-contrast fraction; ignored for a complex `v`.
    scratch : dict, optional
        A cache the caller keeps across calls: the zeroed padded-spectrum
        array for each output shape is allocated once and reused (only its
        corners are ever written), rather than allocated and zeroed per call,
        worth 4% at a 4028^2 fine grid. Ignored under autograd, where every
        call's graph needs its own array.

    Returns
    -------
    torch.Tensor
        Complex ``(..., factor n, factor n)``, complex128 for a double `v`.
    """
    c = absorption_factor(v, alpha)
    if factor == 1:
        return torch.exp((1j * scale * c) * v)
    n = v.shape[-1]
    dtype = torch.promote_types(v.dtype, torch.complex64)
    W = _transmission_weights(n, factor, complex(1j * scale * c), v.device, dtype)
    X = torch.fft.fft2(v.to(dtype)) * W
    m = n * factor
    out = None
    if scratch is not None and not torch.is_grad_enabled():
        key = (*X.shape[:-2], m, dtype, X.device)
        out = scratch.get(key)
        if out is None:
            out = scratch[key] = X.new_zeros((*X.shape[:-2], m, m))
    return torch.fft.ifft2(pad_spectrum_xy(X, m, out)).exp_()


def frequency_grid(nxy: int, pixel_size: float) -> torch.Tensor:
    """
    The radial spatial frequency ``|k|`` of an ``(nxy, nxy)`` FFT grid.

    Native (unshifted) FFT order, DC at index 0, in 1/Angstrom.

    Parameters
    ----------
    nxy : int
        Grid size in pixels.
    pixel_size : float
        Pixel size in Angstrom.

    Returns
    -------
    torch.Tensor
        Shape ``(nxy, nxy)``.
    """
    kx = torch.fft.fftfreq(nxy, pixel_size)
    kxx, kyy = torch.meshgrid(kx, kx, indexing="ij")
    return torch.sqrt(kxx**2 + kyy**2)


def fresnel_propagator(
    k2: torch.Tensor, wavelength: float, distance: float | torch.Tensor
) -> torch.Tensor:
    """
    The Fresnel free-space propagator ``exp(-i pi lambda d k^2)``.

    The paraxial free-space propagator of the multislice method; see [1]_,
    Ch. 6. Its sign pairs with the transmission function ``exp(+i sigma V)``
    and with the transfer function's defocus term: propagating a wave a
    distance ``d`` downstream is the same as overfocusing it by ``d``, since
    an underfocused lens images a plane upstream of the specimen. Until
    2026-10-16 the sign was ``+``, the conjugate, which gave the right
    single-scattering image but walked each slice the wrong way in depth.

    Parameters
    ----------
    k2 : torch.Tensor
        Squared spatial frequency, in 1/Angstrom^2, any shape.
    wavelength : float
        Electron wavelength in Angstrom.
    distance : float or torch.Tensor
        Propagation distance in Angstrom; a tensor broadcasts against ``k2``.

    Returns
    -------
    torch.Tensor
        Complex, the broadcast shape of ``distance`` and ``k2``.

    References
    ----------
    .. [1] Kirkland, E. J. (2010). *Advanced computing in electron microscopy*
       (2nd ed.). Springer. https://doi.org/10.1007/978-1-4419-6533-2
    """
    return torch.exp(-1j * torch.pi * wavelength * distance * k2)


def bandlimit_mask(
    k: torch.Tensor, pixel_size: float, klim: float | None
) -> torch.Tensor | int:
    """
    Kirkland's anti-aliasing bandlimit [1]_ as a binary mask on ``k``.

    Built directly against ``k`` in native (unshifted) FFT order rather
    than via ``disk2d()``, whose disk is centred at index ``n // 2``
    (fftshift convention) and would keep the Nyquist corner while masking
    out DC if multiplied straight into an unshifted spectrum. Binary
    (0.0/1.0) on purpose: the propagation loops fold it into the propagator
    once, a reassociation that is exact only for a binary mask.

    Parameters
    ----------
    k : torch.Tensor
        Radial frequency, see :func:`frequency_grid`.
    pixel_size : float
        Pixel size in Angstrom.
    klim : float, optional
        Cut-off as a fraction of Nyquist. None returns the Python int 1,
        which multiplies as a no-op.

    Returns
    -------
    torch.Tensor or int
        Shape ``(1, nxy, nxy)`` float32, or 1.

    References
    ----------
    .. [1] Kirkland, E. J. (2010). *Advanced computing in electron microscopy*
       (2nd ed.). Springer. https://doi.org/10.1007/978-1-4419-6533-2
    """
    if klim is None:
        return 1
    k_nyquist = 1.0 / (2.0 * pixel_size)
    return (k <= klim * k_nyquist).to(torch.float32)[None, ...]


def oversampled_exp(
    phase: torch.Tensor, factor: int, crop: bool = True
) -> torch.Tensor:
    """
    ``exp(phase)`` evaluated on a grid `factor` times finer, cropped back
    unless `crop` is False.

    The exponential of a band-limited field has harmonics beyond the field's
    own band; evaluated on the field's grid they wrap. This is the one
    operation the single-exponential models (Rytov, projection) share with
    the per-slice transmission of multislice, and it aliases at the same
    level: 1e-2 of the scattered power in 2000 A of ice, 1e-3 in thin ice,
    for either. `factor` 1 is a plain ``torch.exp``.

    Parameters
    ----------
    phase : torch.Tensor
        Complex ``(..., n, n)`` exponent, band-limited to its grid.
    factor : int
        Grid refinement, see :class:`~specter.scattering.Scattering`.
    crop : bool, optional
        Crop the result back to `phase`'s grid (default), or return it on
        the fine grid for the image to be formed there.

    Returns
    -------
    torch.Tensor
        ``(..., n, n)`` complex, or ``(..., factor n, factor n)`` uncropped.
    """
    if factor == 1:
        return torch.exp(phase)
    fine = torch.exp(fourier_upsample_xy(phase, factor))
    return fourier_crop_xy(fine, phase.shape[-1]) if crop else fine


def absorption_factor(V: torch.Tensor, alpha: float) -> complex:
    """
    The complex scalar :func:`~specter.potential.apply_amplitude_contrast`
    multiplies a real potential by, ``sqrt(1 - alpha^2) + i alpha``, or 1
    for a `V` that is already complex (and so carries it).

    For a model that is linear in V, or applies the factor inside an
    elementwise function, this is the scalar to fold in rather than
    materialising the complex volume.

    Parameters
    ----------
    V : torch.Tensor
        The potential the factor would apply to.
    alpha : float
        Amplitude-contrast ratio.

    Returns
    -------
    complex
    """
    if V.is_complex() or alpha == 0:
        return 1.0
    return (1 - alpha**2) ** 0.5 + 1j * alpha


def phase_scale(V: torch.Tensor, sigma: float, dz: float, alpha: float) -> complex:
    """
    The scalar ``i sigma dz`` times :func:`absorption_factor`, which turns
    a slice's potential into its phase in every single-scatter model.

    Parameters
    ----------
    V : torch.Tensor
        The potential the scalar applies to, real or complex.
    sigma : float
        Interaction parameter, see :func:`specter.constants.interaction_parameter`.
    dz : float
        Slice thickness in Angstrom.
    alpha : float
        Amplitude-contrast ratio.

    Returns
    -------
    complex
    """
    return 1j * sigma * dz * absorption_factor(V, alpha)
