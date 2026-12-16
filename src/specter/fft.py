"""
FFT wrappers with a consistent centring convention, FFT-based convolution,
and the Fourier shell correlation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len
from specter.options import ConvMode


def fft2(
    array: torch.Tensor,
    dim: tuple[int, int] | Sequence[int] = (-1, -2),
    shift: bool = False,
) -> torch.Tensor:
    """
    Compute 2D fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input array.
    dim : tuple of int or Sequence of int, optional
        Dimensions along which to compute the FFT. Default is (-1, -2).
    shift : bool, optional
        If True, applies fftshift before and after the FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        2D Fourier transform of input.
    """
    if shift:
        return torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(array, dim=dim), dim=dim), dim=dim
        )
    return torch.fft.fft2(array, dim=dim)


def ifft2(
    array: torch.Tensor,
    dim: tuple[int, int] | Sequence[int] = (-1, -2),
    shift: bool = False,
) -> torch.Tensor:
    """
    Compute 2D inverse fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input array in Fourier space.
    dim : tuple of int or Sequence of int, optional
        Dimensions along which to compute the inverse FFT. Default is (-1, -2).
    shift : bool, optional
        If True, applies fftshift before and after the inverse FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        2D inverse Fourier transform of input.
    """
    if shift:
        return torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(array, dim=dim), dim=dim), dim=dim
        )
    return torch.fft.ifft2(array, dim=dim)


def fft3(
    array: torch.Tensor,
    dim: tuple[int, int, int] | Sequence[int] = (-1, -2, -3),
    shift: bool = False,
) -> torch.Tensor:
    """
    Compute 3D fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input 3D array.
    dim : tuple of int or Sequence of int, optional
        Dimensions along which to compute the FFT. Default is (-1, -2, -3).
    shift : bool, optional
        If True, applies fftshift before and after the FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        3D Fourier transform of input.
    """
    return fftn(array, dim=list(dim), shift=shift)


def ifft3(
    array: torch.Tensor,
    dim: tuple[int, int, int] | Sequence[int] = (-1, -2, -3),
    shift: bool = False,
) -> torch.Tensor:
    """
    Compute 3D inverse fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input 3D array in Fourier space.
    dim : tuple of int or Sequence of int, optional
        Dimensions along which to compute the inverse FFT. Default is (-1, -2, -3).
    shift : bool, optional
        If True, applies fftshift before and after the inverse FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        3D inverse Fourier transform of input.
    """
    return ifftn(array, dim=list(dim), shift=shift)


def fftn(
    array: torch.Tensor, dim: Sequence[int] | None = None, shift: bool = False
) -> torch.Tensor:
    """
    Compute N-dimensional fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input N-dimensional array.
    dim : Sequence of int or None, optional
        Dimensions along which to compute the FFT. If None, computes FFT
        over all dimensions. Default is None.
    shift : bool, optional
        If True, applies fftshift before and after the FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        N-dimensional Fourier transform of input.
    """
    if shift:
        return torch.fft.fftshift(
            torch.fft.fftn(torch.fft.ifftshift(array, dim=dim), dim=dim), dim=dim
        )
    return torch.fft.fftn(array, dim=dim)


def ifftn(
    array: torch.Tensor, dim: Sequence[int] | None = None, shift: bool = False
) -> torch.Tensor:
    """
    Compute N-dimensional inverse fast Fourier transform.

    Parameters
    ----------
    array : torch.Tensor
        Input N-dimensional array in Fourier space.
    dim : Sequence of int or None, optional
        Dimensions along which to compute the inverse FFT. If None, computes
        inverse FFT over all dimensions. Default is None.
    shift : bool, optional
        If True, applies fftshift before and after the inverse FFT to center
        zero-frequency component. Default is False.

    Returns
    -------
    result : torch.Tensor
        N-dimensional inverse Fourier transform of input.
    """
    if shift:
        return torch.fft.fftshift(
            torch.fft.ifftn(torch.fft.ifftshift(array, dim=dim), dim=dim), dim=dim
        )
    return torch.fft.ifftn(array, dim=dim)


def fftconvolve(
    in1: torch.Tensor,
    in2: torch.Tensor,
    mode: ConvMode = "full",
    axes: int | Sequence[int] | None = None,
) -> torch.Tensor:
    """From scipy fftconvolve.

    Convolve two N-dimensional arrays using FFT.

    Convolve `in1` and `in2` using the fast Fourier transform method, with
    the output size determined by the `mode` argument.

    This is generally much faster than `convolve` for large arrays (n > ~500),
    but can be slower when only a few output values are needed, and can only
    output float arrays (int or object array inputs will be cast to float).

    As of v0.19, `convolve` automatically chooses this method or the direct
    method based on an estimation of which is faster.

    Parameters
    ----------
    in1 : torch.Tensor
        First input.
    in2 : torch.Tensor
        Second input. Should have the same number of dimensions as `in1`.
    mode : str {'full', 'valid', 'same'}, optional
        A string indicating the size of the output:

        ``full``
           The output is the full discrete linear convolution
           of the inputs. (Default)
        ``valid``
           The output consists only of those elements that do not
           rely on the zero-padding. In 'valid' mode, either `in1` or `in2`
           must be at least as large as the other in every dimension.
        ``same``
           The output is the same size as `in1`, centered
           with respect to the 'full' output.
    axes : int or array_like of ints or None, optional
        Axes over which to compute the convolution.
        The default is over all axes.

    Returns
    -------
    out : torch.Tensor
        An N-dimensional array containing a subset of the discrete linear
        convolution of `in1` with `in2`.
    """

    if in1.ndim == in2.ndim == 0:  # scalar inputs
        return in1 * in2
    elif in1.ndim != in2.ndim:
        raise ValueError("in1 and in2 should have the same dimensionality")
    elif in1.numel() == 0 or in2.numel() == 0:  # empty arrays
        return torch.tensor([])

    s1 = in1.shape
    s2 = in2.shape

    if axes is None:
        axes = [i for i in range(len(in1.shape))]  # assume ndim convolution.
    elif isinstance(axes, int):
        axes = [axes]

    # Handle negative axes
    axes = [a + in1.ndim if a < 0 else a for a in axes]

    shape = [
        max((s1[i], s2[i])) if i not in axes else s1[i] + s2[i] - 1
        for i in range(in1.ndim)
    ]

    ret = _freq_domain_conv(in1, in2, axes, shape, calc_fast_len=True)

    return _apply_conv_mode(ret, s1, s2, mode, axes)


# Conservative margin under the ~2**31 (INT32_MAX) per-sample spatial-size
# limit that trips PyTorch/cuDNN's "large non-batch-splittable
# convolutions" warning on cuDNN < 9.3 without the v8 API. Past that point
# PyTorch silently falls back to an unfold/im2col-based convolution whose
# memory cost is O(output_elements * kernel_elements) -- a few voxels of
# kernel turning into a >1 TB allocation attempt for a volume the size
# IceBank.generate_big_ice can request. Chunking below this keeps every
# individual conv3d call on the cheap, direct cuDNN path regardless of the
# cuDNN version actually installed.
_CUDNN_SAFE_CONV3D_SPATIAL_ELEMENTS = 2**30


def _conv3d_same_core(
    volume: torch.Tensor, weight: torch.Tensor, kz: int, ky: int, kx: int
) -> torch.Tensor:
    """'same'-mode conv3d (see :func:`spatial_convolve3d_same`) for a chunk
    small enough to hand to a single ``F.conv3d`` call directly."""
    full = F.conv3d(volume.unsqueeze(1), weight, padding=(kz - 1, ky - 1, kx - 1))
    full = full.squeeze(1)
    z0, y0, x0 = (kz - 1) // 2, (ky - 1) // 2, (kx - 1) // 2
    z, y, x = volume.shape[-3:]
    return full[:, z0 : z0 + z, y0 : y0 + y, x0 : x0 + x]


def spatial_convolve3d_same(
    volume: torch.Tensor,
    kernel: torch.Tensor,
    _max_spatial_elements: int = _CUDNN_SAFE_CONV3D_SPATIAL_ELEMENTS,
) -> torch.Tensor:
    """
    Direct (non-FFT) 'same'-mode 3D convolution of a batched volume with a
    single kernel shared across the batch, matching ``fftconvolve(volume,
    kernel, mode="same", axes=(-3, -2, -1))`` exactly -- including its
    centered-crop convention for even-sized kernel axes (see
    :func:`_centered`) -- but via ``torch.nn.functional.conv3d`` instead of
    an FFT.

    FFT convolution pays the cost of transforming the *entire* volume into
    (complex-valued, ~2x memory) frequency space regardless of kernel size.
    Direct convolution's cost instead scales with the kernel, not the
    volume, so for a kernel that is tiny relative to the volume -- e.g. a
    ~4-15 voxel atomic potential kernel (:func:`specter.ice._kernels.
    build_atomic_potential_kernel`) convolved against an ice volume with
    billions of voxels in :meth:`specter.ice.IceBank.generate_big_ice` --
    this avoids an OOM that plain ``fftconvolve`` hits on volumes too large
    to hold several complex-valued copies of at once. ``conv3d`` computes
    cross-correlation (no kernel flip), so the kernel is flipped here to
    recover true convolution.

    When a single sample's spatial size (``Z*Y*X``) exceeds
    ``_max_spatial_elements``, the volume is convolved in Z-chunks instead
    of one ``conv3d`` call -- see ``_CUDNN_SAFE_CONV3D_SPATIAL_ELEMENTS``.
    Each chunk is extended by ``kz - 1`` voxels of real neighboring context
    on either side (clipped at the true volume boundary, where zero-padding
    is correct anyway) before convolving, so its cropped core exactly
    matches what a single whole-volume call would have produced -- chunking
    changes only memory/compute path, never the result.

    Parameters
    ----------
    volume : torch.Tensor
        Shape (B, Z, Y, X).
    kernel : torch.Tensor
        Shape (Z', Y', X') or (1, Z', Y', X'); the same kernel is applied
        to every volume in the batch.

    Returns
    -------
    torch.Tensor
        Convolved volume, shape (B, Z, Y, X).
    """
    if kernel.ndim == 4:
        kernel = kernel.squeeze(0)
    kz, ky, kx = kernel.shape
    weight = (
        kernel.flip([0, 1, 2])
        .to(device=volume.device, dtype=volume.dtype)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    z, y, x = volume.shape[-3:]
    if z * y * x <= _max_spatial_elements:
        return _conv3d_same_core(volume, weight, kz, ky, kx)

    halo = kz - 1
    chunk_z = max(1, _max_spatial_elements // (y * x))
    out = torch.empty_like(volume)
    for z0 in range(0, z, chunk_z):
        z1 = min(z0 + chunk_z, z)
        ctx0 = max(0, z0 - halo)
        ctx1 = min(z, z1 + halo)
        chunk_out = _conv3d_same_core(volume[:, ctx0:ctx1], weight, kz, ky, kx)
        out[:, z0:z1] = chunk_out[:, z0 - ctx0 : z0 - ctx0 + (z1 - z0)]
    return out


def spatial_convolve2d_same(
    images: torch.Tensor,
    kernel: torch.Tensor,
) -> torch.Tensor:
    """
    Direct (non-FFT) 'same'-mode 2D convolution of a batch of images with a
    single shared kernel, matching ``fftconvolve(images, kernel, mode="same",
    axes=(-2, -1))`` exactly -- including its centered-crop convention for
    even-sized kernel axes (see :func:`_centered`).

    The 2D twin of :func:`spatial_convolve3d_same`, and the reason it exists
    is the same: ``F.conv2d(..., padding="same")`` pads *asymmetrically* when
    a kernel axis is even, which offsets the result half a pixel relative to
    the centered convention every other potential path in specter uses. Even
    kernels are the common case, not the exotic one -- 20 of the 36 pixel
    sizes between 0.5 and 4.0 Å produce one (see
    :func:`specter.potential.compute_supersampling_parameters`).

    No chunking counterpart to :func:`spatial_convolve3d_same`'s is needed:
    the 2D path convolves single ``(ny, nx)`` slices, which stay far below
    the cuDNN spatial-size limit that motivates chunking in 3D.

    ``conv2d`` computes cross-correlation (no kernel flip), so the kernel is
    flipped here to recover true convolution. Atomic potential kernels are
    radially symmetric, making the flip a no-op for them, but this is a
    general-purpose convolution and should behave like one.

    Parameters
    ----------
    images : torch.Tensor
        Shape (B, Y, X).
    kernel : torch.Tensor
        Shape (Y', X') or (1, Y', X'); applied to every image in the batch.

    Returns
    -------
    torch.Tensor
        Convolved images, shape (B, Y, X).
    """
    if kernel.ndim == 3:
        kernel = kernel.squeeze(0)
    ky, kx = kernel.shape
    weight = (
        kernel.flip([0, 1])
        .to(device=images.device, dtype=images.dtype)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    full = F.conv2d(images.unsqueeze(1), weight, padding=(ky - 1, kx - 1)).squeeze(1)
    y0, x0 = (ky - 1) // 2, (kx - 1) // 2
    y, x = images.shape[-2:]
    return full[:, y0 : y0 + y, x0 : x0 + x]


def _freq_domain_conv(
    in1: torch.Tensor,
    in2: torch.Tensor,
    axes: list[int],
    shape: list[int],
    calc_fast_len: bool = False,
) -> torch.Tensor:
    """From scipy.signal._signaltools

    Convolve two arrays in the frequency domain.

    This function implements only base the FFT-related operations.
    Specifically, it converts the signals to the frequency domain, multiplies
    them, then converts them back to the time domain.  Calculations of axes,
    shapes, convolution mode, etc. are implemented in higher level-functions,
    such as `fftconvolve` and `oaconvolve`.  Those functions should be used
    instead of this one.

    Parameters
    ----------
    in1 : torch.Tensor
        First input.
    in2 : torch.Tensor
        Second input. Should have the same number of dimensions as `in1`.
    axes : list of int
        Axes over which to compute the FFTs.
    shape : list of int
        The sizes of the FFTs.
    calc_fast_len : bool, optional
        If `True`, set each value of `shape` to the next fast FFT length.
        Default is `False`, use `axes` as-is.

    Returns
    -------
    out : torch.Tensor
        An N-dimensional array containing the discrete linear convolution of
        `in1` with `in2`.
    """
    if not len(axes):
        return in1 * in2

    complex_result = torch.is_complex(in1) or torch.is_complex(in2)

    fshape: list[int]
    if calc_fast_len:
        # Speed up FFT by padding to optimal size.
        fshape = [next_fast_len(shape[a], not complex_result) for a in axes]
    else:
        fshape = shape

    if not complex_result:
        fft, ifft = torch.fft.rfftn, torch.fft.irfftn
    else:
        fft, ifft = torch.fft.fftn, torch.fft.ifftn

    sp1 = fft(in1, fshape, dim=axes)
    sp2 = fft(in2, fshape, dim=axes)

    if torch.is_grad_enabled() and (in1.requires_grad or in2.requires_grad):
        ret = ifft(sp1 * sp2, fshape, dim=axes)
    else:
        # The product is a third spectrum-sized complex array held while both
        # inputs' spectra are still alive; for a 512^3 ice volume each is
        # 0.6 GB, and the transient sum was the peak of the whole particle
        # forward pass. Multiply into sp1 and release sp2 before the inverse.
        sp1.mul_(sp2)
        del sp2
        ret = ifft(sp1, fshape, dim=axes)
        del sp1

    if calc_fast_len:
        fslice = tuple([slice(sz) for sz in shape])
        ret = ret[fslice]

    return ret


def _centered(
    arr: torch.Tensor, newshape: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    """From scipy.signal._signaltools"""
    # Return the center newshape portion of the array.
    newshape = torch.as_tensor(newshape)
    currshape = torch.tensor(arr.shape)
    startind = (currshape - newshape) // 2
    endind = startind + newshape
    myslice = [slice(startind[k], endind[k]) for k in range(len(endind))]
    return arr[tuple(myslice)]


def frequency_shells(
    n: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Radius, shell index and Hermitian weight of every half-spectrum voxel.

    Parameters
    ----------
    n : int
        Box size of a cubic volume.
    device : torch.device or str
        Device of the returned grids.

    Returns
    -------
    radius : torch.Tensor
        ``|k|`` in voxels of the Fourier grid, shape ``(n, n, n // 2 + 1)``.
    shell : torch.Tensor
        ``round(radius)``, clamped to ``n // 2``, as int64: the cube's corners
        count towards the Nyquist shell.
    weight : torch.Tensor
        2 for the columns the half spectrum stands in for twice, else 1, so
        a weighted sum over it is the sum over the full spectrum.
    """
    fz = torch.fft.fftfreq(n, device=device)
    fx = torch.fft.rfftfreq(n, device=device)
    radius = (
        torch.sqrt(
            fx[None, None] ** 2 + fz[None, :, None] ** 2 + fz[:, None, None] ** 2
        )
        * n
    )
    shell = torch.round(radius).long().clamp(max=n // 2)
    weight = torch.full_like(radius, 2.0)
    weight[..., 0] = 1.0
    if n % 2 == 0:
        weight[..., -1] = 1.0
    return radius, shell, weight


def _shell_sum(
    x: torch.Tensor, shell: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    n_shells = int(shell.max()) + 1
    out = torch.zeros(n_shells, device=x.device, dtype=x.dtype)
    return out.index_add_(0, shell.flatten(), (x * weight).flatten())


def fourier_shell_correlation(
    volume1: torch.Tensor,
    volume2: torch.Tensor,
    pixel_size: float = 1.0,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the Fourier Shell Correlation (FSC) between two 3D volumes.

    The FSC of Harauz & van Heel (1986) [1]_: the normalised cross-correlation
    of the two volumes' Fourier coefficients over each shell of constant
    spatial frequency, one shell per Fourier voxel (`frequency_shells`).

    Parameters
    ----------
    volume1, volume2 : torch.Tensor
        Real-space 3D volumes of shape (N, N, N).
    pixel_size : float, optional
        Pixel size in Å (or consistent units). Default is 1.
    mask : torch.Tensor, optional
        Multiplied into both volumes first, moved to their device.

    Returns
    -------
    k : torch.Tensor
        Spatial frequency of each shell (units: 1/pixelsize), from 0 to
        Nyquist; the corners of the Fourier cube count towards the last shell.
    fsc : torch.Tensor
        FSC curve, one value per shell, ``N // 2 + 1`` values.

    Raises
    ------
    ValueError
        If the volumes differ in shape, or are not cubic. Shells are binned by
        voxel-index radius, which coincides with physical frequency only when
        every axis has the same length; a non-cubic volume would otherwise
        return a silently wrong ``k`` axis.

    References
    ----------
    .. [1] Harauz, G., & van Heel, M. (1986). Exact filters for general
       geometry three dimensional reconstruction. *Optik*, 73, 146–156.
    """
    if volume1.shape != volume2.shape:
        raise ValueError(
            f"Volumes must have the same shape, got {tuple(volume1.shape)} "
            f"and {tuple(volume2.shape)}."
        )
    if volume1.ndim != 3 or len(set(volume1.shape)) != 1:
        raise ValueError(
            "fourier_shell_correlation requires cubic (N, N, N) volumes, got "
            f"{tuple(volume1.shape)}."
        )
    if mask is not None:
        mask = mask.to(volume1.device)
        volume1, volume2 = volume1 * mask, volume2 * mask

    n = volume1.shape[0]
    _, shell, weight = frequency_shells(n, volume1.device)
    f1, f2 = torch.fft.rfftn(volume1), torch.fft.rfftn(volume2)
    num = _shell_sum((f1 * f2.conj()).real, shell, weight)
    den = torch.sqrt(
        _shell_sum(f1.abs() ** 2, shell, weight)
        * _shell_sum(f2.abs() ** 2, shell, weight)
    )
    fsc = num / den.clamp(min=torch.finfo(den.dtype).tiny)
    k = torch.arange(len(fsc), device=fsc.device) / (n * float(pixel_size))
    return k, fsc


def fsc_crossing(fsc: np.ndarray | torch.Tensor, threshold: float = 0.143) -> float:
    """
    The shell, interpolated, where an FSC first falls below `threshold`.

    The *first* crossing, as RELION and CryoSPARC report it: a masked FSC
    can rise again toward Nyquist when both maps share the mask, and reading
    the last crossing would report that artefact as resolution. A crossing
    is a shell at or above `threshold` followed by one below it, so a curve
    that starts below, as a map-to-model FSC does at the shells the data
    leave undetermined (the map's mean), is read where it falls after rising.

    Parameters
    ----------
    fsc : array_like
        FSC per shell.
    threshold : float
        Crossing level.

    Returns
    -------
    float
        Shell index (Fourier voxels); the last shell when it never falls
        below after reaching `threshold`, and 0 when it never reaches it.
    """
    # In the curve's own precision: the solver's mask search compares
    # crossings computed this way, and float64 would move them in the last bits.
    f = fsc.detach().cpu().numpy() if isinstance(fsc, torch.Tensor) else np.asarray(fsc)
    crossed = np.nonzero((f[:-1] >= threshold) & (f[1:] < threshold))[0]
    if len(crossed) == 0:
        return float(len(f) - 1) if bool((f >= threshold).any()) else 0.0
    i = int(crossed[0]) + 1
    return float((i - 1) + (f[i - 1] - threshold) / (f[i - 1] - f[i]))


def _apply_conv_mode(
    ret: torch.Tensor,
    s1: Sequence[int],
    s2: Sequence[int],
    mode: ConvMode,
    axes: list[int],
) -> torch.Tensor:
    """From scipy.signal._signaltools

    Calculate the convolution result shape based on the `mode` argument.

    Returns the result sliced to the correct size for the given mode.

    Parameters
    ----------
    ret : torch.Tensor
        The result array, with the appropriate shape for the 'full' mode.
    s1 : list of int
        The shape of the first input.
    s2 : list of int
        The shape of the second input.
    mode : str {'full', 'valid', 'same'}
        A string indicating the size of the output.
        See the documentation `fftconvolve` for more information.
    axes : list of int
        Axes over which to compute the convolution.

    Returns
    -------
    ret : torch.Tensor
        A copy of `res`, sliced to the correct size for the given `mode`.
    """
    if mode == "full":
        return ret.clone()
    elif mode == "same":
        return _centered(ret, s1).clone()
    elif mode == "valid":
        shape_valid = [
            ret.shape[a] if a not in axes else s1[a] - s2[a] + 1
            for a in range(ret.ndim)
        ]
        return _centered(ret, shape_valid).clone()
    else:
        raise ValueError("acceptable mode flags are 'valid', 'same', or 'full'")


def apply_radial_envelope_(
    v: torch.Tensor,
    pixel_size: float,
    envelope: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """
    Multiply a ``(Z, Y, X)`` volume by a radial envelope in Fourier space, in place.

    The shared step of :func:`specter.potential.apply_dose_damage` (damage
    to a specimen's potential) and :func:`specter.ice.apply_solvent_exposure`
    (the solvent's loss of coherence over an exposure): both are isotropic
    filters of a 3D field, so rotating the field commutes with them.

    Parameters
    ----------
    v : torch.Tensor
        Real volume, ``(Z, Y, X)``, filtered in place on its own device.
    pixel_size : float
        Voxel size in Angstrom.
    envelope : callable
        Maps a 1D tensor of |k| in 1/Angstrom to the factor applied there.
        Tabulated once on a radial grid; it should be 1 at k = 0 to keep
        the volume's mean.

    Notes
    -----
    A CUDA canvas the device can hold once but not twice (thick ice in a
    large box) cannot also hold its half-spectrum. On a CUDA out-of-memory
    error the transform runs on the host instead and the result is copied
    back into `v`: slow, but the same arithmetic. Both callers take this
    path, so neither can fail where the other falls back.
    """
    try:
        _apply_radial_envelope_on_device_(v, pixel_size, envelope)
    except torch.OutOfMemoryError:
        if not v.is_cuda:
            raise
        torch.cuda.empty_cache()
        host = v.cpu()
        _apply_radial_envelope_on_device_(host, pixel_size, envelope)
        v.copy_(host)
        del host


def _apply_radial_envelope_on_device_(
    v: torch.Tensor,
    pixel_size: float,
    envelope: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """:func:`apply_radial_envelope_` on `v`'s own device, with no fallback."""
    spectrum = _radial_rfft3(v)
    _multiply_radial_envelope(spectrum, spectrum, v.shape, pixel_size, envelope)
    _radial_irfft3_into(spectrum, v)
    del spectrum


def convolve_periodic_radial_(
    v: torch.Tensor,
    kernel: torch.Tensor,
    pixel_size: float,
    envelope: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """
    Convolve a volume periodically with a kernel and filter it by a radial
    envelope, in place, in one pass through its spectrum.

    The same result, to float rounding, as the periodic convolution of
    :func:`~specter.potential.potential_from_deltas` (``boundary="periodic"``,
    the kernel's centre voxel ``k // 2`` on each delta) followed by
    :func:`apply_radial_envelope_`: both are periodic filters on the same
    grid, so their transfer functions multiply. Done separately, a deep
    canvas was transformed twice; this transforms it once. What an ice draw
    under an exposure filter costs (1709 x 512^2: 0.21 s against 0.08 s).

    The kernel's transfer function on the canvas grid is formed a z-slab at a
    time from the 2D transforms of its planes, so no canvas-sized copy of it
    is held.

    Parameters
    ----------
    v : torch.Tensor
        Real volume, ``(Z, Y, X)``, filtered in place on its own device.
    kernel : torch.Tensor
        ``(kz, ky, kx)``, no larger than `v` along any axis.
    pixel_size : float
        Voxel size in Angstrom.
    envelope : callable
        As for :func:`apply_radial_envelope_`.

    Notes
    -----
    On a CUDA out-of-memory error the transform runs on the host, as for
    :func:`apply_radial_envelope_`.
    """
    if any(k > n for k, n in zip(kernel.shape, v.shape)):
        raise ValueError(
            f"kernel {tuple(kernel.shape)} is larger than the volume "
            f"{tuple(v.shape)} along some axis; a periodic convolution would "
            "wrap the kernel onto itself"
        )
    try:
        _convolve_periodic_radial_on_device_(v, kernel, pixel_size, envelope)
    except torch.OutOfMemoryError:
        if not v.is_cuda:
            raise
        torch.cuda.empty_cache()
        host = v.cpu()
        _convolve_periodic_radial_on_device_(host, kernel, pixel_size, envelope)
        v.copy_(host)
        del host


def _convolve_periodic_radial_on_device_(
    v: torch.Tensor,
    kernel: torch.Tensor,
    pixel_size: float,
    envelope: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """:func:`convolve_periodic_radial_` on `v`'s own device, with no fallback."""
    nz, ny, nx = v.shape
    kz, ky, kx = kernel.shape
    cz, cy, cx = kz // 2, ky // 2, kx // 2
    # Each kernel plane on the (Y, X) grid, its centre voxel at the origin,
    # transformed: K^(m, ky, kx) = sum_j exp(-2 pi i m (j - cz) / nz) K2_j.
    planes = torch.zeros((kz, ny, nx), dtype=v.dtype, device=v.device)
    planes[:, :ky, :kx] = kernel.to(device=v.device, dtype=v.dtype)
    planes = torch.roll(planes, shifts=(-cy, -cx), dims=(1, 2))
    k2 = torch.fft.rfft2(planes).reshape(kz, -1)
    del planes
    offsets = torch.arange(kz, device=v.device, dtype=torch.float64) - cz

    def factor(z0: int, z1: int) -> torch.Tensor:
        m = torch.arange(z0, z1, device=v.device, dtype=torch.float64)
        turns = torch.remainder(m[:, None] * offsets[None, :], nz) / nz
        phase = torch.polar(torch.ones_like(turns), -2 * np.pi * turns)
        return (phase.to(k2.dtype) @ k2).reshape(z1 - z0, ny, nx // 2 + 1)

    spectrum = _radial_rfft3(v)
    _multiply_radial_envelope(
        spectrum, spectrum, v.shape, pixel_size, envelope, factor=factor
    )
    _radial_irfft3_into(spectrum, v)
    del spectrum


_RADIAL_FFT_MAX_ELEMENTS = 1 << 22
_RADIAL_FFT_SINGLE_BATCH_ELEMENTS = 1 << 26


def _radial_chunks(nz: int, ny: int, nkx: int) -> tuple[int, int]:
    """Keep small single-batch plans; bound large FFT batches to ~2^22."""
    # Changing a cuFFT batch can change its last-bit rounding. A tiny change
    # in an expected electron count can then change the random stream in
    # the coincidence detector. Preserve the existing single-batch plans
    # when the whole half-spectrum fits the previous 2^26-element budget.
    if nz * ny * nkx <= _RADIAL_FFT_SINGLE_BATCH_ELEMENTS:
        return nz, ny
    slab = max(1, min(nz, _RADIAL_FFT_MAX_ELEMENTS // max(1, ny * nkx)))
    ychunk = max(1, min(ny, _RADIAL_FFT_MAX_ELEMENTS // max(1, nz * nkx)))
    return slab, ychunk


def _radial_rfft3(v: torch.Tensor) -> torch.Tensor:
    """
    The 3D half-spectrum of a ``(Z, Y, X)`` volume, computed separably.

    The half-spectrum is as large as the volume itself, and it is the one
    transient this keeps. A single rfftn/irfftn pair is not that: cuFFT's
    3D workspace took the peak to 5x the canvas (26.8 GiB for 5.3 GiB at
    1368 x 1024^2), which is exactly the thick-ice case that matters. So
    the transform is done separably and chunked -- rfft2 over (Y, X) a
    z-slab at a time into a preallocated spectrum, fft along Z a y-chunk
    at a time in place, and the inverse the same way back -- so large-field
    scratch stays near 2^22 elements per batch, with a minimum of one xy
    plane or one y-row of complete z-lines. Smaller fields whose
    complete half-spectrum fits 2^26 elements retain their previous single
    batches, preserving cuFFT rounding and seeded detector realizations.
    These are batches of independent 2D transforms or independent z-lines,
    not truncated spatial transforms:
    every frequency and the full 3D volume are still processed.
    """
    nz, ny, nx = v.shape
    nkx = nx // 2 + 1
    slab, ychunk = _radial_chunks(nz, ny, nkx)
    spectrum = torch.empty((nz, ny, nkx), dtype=torch.complex64, device=v.device)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        spectrum[z0:z1] = torch.fft.rfft2(v[z0:z1])
    for y0 in range(0, ny, ychunk):
        y1 = min(ny, y0 + ychunk)
        spectrum[:, y0:y1] = torch.fft.fft(spectrum[:, y0:y1], dim=0)
    return spectrum


# Interpolation keeps float coordinates and two int64 indices, unlike the
# FFT's single complex chunk. Bound it separately and reuse scratch so
# weighting does not add several GiB above a thick padded half-spectrum.
_RADIAL_ENVELOPE_MAX_ELEMENTS = 1 << 22


class _RadialWeight:
    """
    A radial envelope tabulated over a half-spectrum's ``|k|``, read back per block.

    The envelope is a function of ``|k|`` alone, so it is tabulated once on a
    fine radial grid and read back by linear interpolation rather than
    evaluated on every voxel of every slab. That matters for the frame sum,
    which is a loop over frames each gathering a per-frequency weight: on a
    600 x 1200^2 canvas evaluating it per slab cost 2.4x the whole forward
    pass. 4096 points over the corner frequency is a spacing of ~2e-4 1/A
    against an envelope whose scale of variation is ~1e-2. The weight of a
    voxel depends on its own frequency only, so any block of the spectrum is
    weighted exactly as it is inside the whole.
    """

    n_table = 4096

    def __init__(
        self,
        shape: Sequence[int],
        pixel_size: float,
        envelope: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> None:
        nz, ny, nx = shape
        self.kz = torch.fft.fftfreq(nz, d=pixel_size, device=device)
        ky = torch.fft.fftfreq(ny, d=pixel_size, device=device)
        kx = torch.fft.rfftfreq(nx, d=pixel_size, device=device)
        self.kyx = ky[:, None] ** 2 + kx[None, :] ** 2
        self.k_max = float(
            torch.sqrt(
                self.kz.abs().max() ** 2 + ky.abs().max() ** 2 + kx.abs().max() ** 2
            )
        )
        k_table = torch.linspace(0.0, self.k_max, self.n_table, device=device)
        self.table = envelope(k_table)

    def __call__(self, z0: int, z1: int, y0: int, y1: int) -> torch.Tensor:
        """The ``(z1 - z0, y1 - y0, X // 2 + 1)`` weight of one block."""
        n_table = self.n_table
        # These are private scratch arrays. Reuse their storage as their
        # previous values die, preserving the existing operation order and
        # the same 4096-point table and interpolation arithmetic.
        pos = torch.sqrt(self.kz[z0:z1, None, None] ** 2 + self.kyx[None, y0:y1])
        pos.div_(self.k_max).mul_(n_table - 1).clamp_(0, n_table - 1)
        lo = pos.floor()
        i0 = lo.long()
        frac = pos.sub_(lo)
        del lo
        i1 = (i0 + 1).clamp_(max=n_table - 1)
        weight = self.table[i0]
        weight.lerp_(self.table[i1], frac)
        return weight


def _multiply_radial_envelope(
    spectrum: torch.Tensor,
    out: torch.Tensor,
    shape: Sequence[int],
    pixel_size: float,
    envelope: Callable[[torch.Tensor], torch.Tensor],
    factor: Callable[[int, int], torch.Tensor] | None = None,
) -> None:
    """
    ``out = spectrum * envelope(|k|)``, a z-slab at a time; `out` may be `spectrum`.

    `factor(z0, z1)`, when given, is a further ``(z1 - z0, Y, X // 2 + 1)``
    transfer function the slab's envelope is multiplied by first.
    """
    nz, ny, nx = shape
    slab = max(1, min(nz, _RADIAL_ENVELOPE_MAX_ELEMENTS // (ny * (nx // 2 + 1))))
    radial = _RadialWeight(shape, pixel_size, envelope, spectrum.device)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        weight = radial(z0, z1, 0, ny)
        if factor is not None:
            weight = factor(z0, z1).mul_(weight)
        if out is spectrum:
            spectrum[z0:z1] *= weight
        else:
            torch.mul(spectrum[z0:z1], weight, out=out[z0:z1])
        del weight


def _radial_irfft3_into(spectrum: torch.Tensor, v: torch.Tensor) -> None:
    """Invert :func:`_radial_rfft3` into `v`, overwriting `spectrum` on the way."""
    nz, ny, nx = v.shape
    slab, ychunk = _radial_chunks(nz, ny, nx // 2 + 1)
    for y0 in range(0, ny, ychunk):
        y1 = min(ny, y0 + ychunk)
        spectrum[:, y0:y1] = torch.fft.ifft(spectrum[:, y0:y1], dim=0)
    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        v[z0:z1] = torch.fft.irfft2(spectrum[z0:z1], s=(ny, nx))


class RadialSpectrum:
    """
    A volume's 3D spectrum, kept for filtering it by many radial envelopes.

    :func:`apply_radial_envelope_` transforms a volume, filters it and
    transforms it back, once. A caller that needs the same volume under
    several envelopes (one damage state per tilt of a series) would repeat
    the forward transform each time; this keeps its result instead, so each
    filtered copy costs one inverse transform. Every copy is identical to
    :func:`apply_radial_envelope_` applied to a copy of the volume.

    Parameters
    ----------
    v : torch.Tensor
        Real volume, ``(Z, Y, X)``. Not modified, and not referenced after
        construction.
    pixel_size : float
        Voxel size in Angstrom.

    Notes
    -----
    Resident memory is the half-spectrum, about the volume's own size in
    complex64, plus a second half-spectrum of scratch allocated on the first
    :meth:`filter_into`, which the separable inverse transform overwrites.

    The spectrum, the scratch and the destination need not share a device
    (:meth:`place`). The transform then runs on the compute device a block
    at a time: the inverse along Z a y-chunk of complete z-lines at a time,
    read from the spectrum and written to the scratch, then the inverse
    along (Y, X) a z-slab at a time, read from the scratch and written to
    the destination. Device memory beyond the tensors placed there stays at
    the size of one block, and each block is the same batch of independent
    transforms as when everything is resident.
    """

    def __init__(self, v: torch.Tensor, pixel_size: float) -> None:
        if v.ndim != 3:
            raise ValueError(f"expected a (Z, Y, X) volume, got shape {v.shape}")
        self.shape = tuple(v.shape)
        self.dtype = v.dtype
        self.pixel_size = pixel_size
        self.spectrum = _radial_rfft3(v)
        self._work: torch.Tensor | None = None
        self._work_device: torch.device | None = None

    @property
    def device(self) -> torch.device:
        """Where the spectrum lives."""
        return self.spectrum.device

    @property
    def work_device(self) -> torch.device:
        """Where the scratch half-spectrum lives, or will be allocated."""
        return self.device if self._work_device is None else self._work_device

    @property
    def nbytes(self) -> int:
        """Bytes of one half-spectrum: the spectrum, or its scratch."""
        return self.spectrum.nbytes

    def to(self, device: torch.device | str) -> RadialSpectrum:
        """Move the spectrum, and the scratch with it, to `device`, in place."""
        self.spectrum = self.spectrum.to(device)
        self._work = None
        self._work_device = None
        return self

    def place(
        self, device: torch.device | str, work_device: torch.device | str
    ) -> RadialSpectrum:
        """
        Put the spectrum on `device` and its scratch on `work_device`, in place.

        Scratch already allocated is released when it moves and allocated
        again on the next :meth:`filter_into`, since its contents are not
        kept between calls.
        """
        device, work_device = torch.device(device), torch.device(work_device)
        if self.spectrum.device != device:
            self.spectrum = self.spectrum.to(device)
        if self._work is not None and self._work.device != work_device:
            self._work = None
        self._work_device = work_device
        return self

    def filter_into(
        self,
        out: torch.Tensor,
        envelope: Callable[[torch.Tensor], torch.Tensor],
        add: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """
        Write the volume filtered by `envelope` into `out`.

        Parameters
        ----------
        out : torch.Tensor
            Real ``(Z, Y, X)`` destination, on any device.
        envelope : callable
            As for :func:`apply_radial_envelope_`.
        add : torch.Tensor, optional
            A real ``(Z, Y, X)`` volume, on any device, added to the filtered
            one before it is written. Default None.
        device : torch.device or str, optional
            Where the transforms run. Default the device of `out`.

        Returns
        -------
        torch.Tensor
            `out`.
        """
        if tuple(out.shape) != self.shape:
            raise ValueError("out must match the spectrum's volume shape")
        if add is not None and tuple(add.shape) != self.shape:
            raise ValueError("add must match the spectrum's volume shape")
        dev = out.device if device is None else torch.device(device)
        if self._work is None:
            self._work = torch.empty(
                self.spectrum.shape, dtype=self.spectrum.dtype, device=self.work_device
            )
        devices = {self.spectrum.device, self._work.device, out.device, dev}
        if add is not None:
            devices.add(add.device)
        if len(devices) == 1:
            _multiply_radial_envelope(
                self.spectrum, self._work, self.shape, self.pixel_size, envelope
            )
            _radial_irfft3_into(self._work, out)
            if add is not None:
                out.add_(add)
            return out
        self._streamed_filter_into(out, envelope, add, dev)
        return out

    def _streamed_filter_into(
        self,
        out: torch.Tensor,
        envelope: Callable[[torch.Tensor], torch.Tensor],
        add: torch.Tensor | None,
        dev: torch.device,
    ) -> None:
        """:meth:`filter_into` across devices, a block at a time on `dev`."""
        nz, ny, nx = self.shape
        nkx = nx // 2 + 1
        work = cast(torch.Tensor, self._work)
        slab, ychunk = _radial_chunks(nz, ny, nkx)
        radial = _RadialWeight(self.shape, self.pixel_size, envelope, dev)
        staged = _Staged(dev)
        for y0 in range(0, ny, ychunk):
            y1 = min(ny, y0 + ychunk)
            # A copy even on `dev`: the block is weighted in place.
            block = staged.upload(self.spectrum[:, y0:y1], copy=True)
            # In z-slabs, so that the weight's scratch stays within the
            # envelope budget where the chunk is a small volume's whole.
            wslab = max(
                1, min(nz, _RADIAL_ENVELOPE_MAX_ELEMENTS // max(1, (y1 - y0) * nkx))
            )
            for z0 in range(0, nz, wslab):
                z1 = min(nz, z0 + wslab)
                block[z0:z1] *= radial(z0, z1, y0, y1)
            staged.download(torch.fft.ifft(block, dim=0), work[:, y0:y1])
            del block
        staged.flush()
        for z0 in range(0, nz, slab):
            z1 = min(nz, z0 + slab)
            plane = torch.fft.irfft2(staged.upload(work[z0:z1]), s=(ny, nx))
            if add is not None:
                plane.add_(staged.upload(add[z0:z1]))
            staged.download(plane, out[z0:z1])
            del plane
        staged.flush()


class _Staged:
    """
    Copies between host blocks and `dev` through reused pinned buffers.

    A pageable host block, and a strided one most of all, crosses at a third
    of the rate a pinned one does (6 against 18 GiB/s measured on an L40 for
    a y-chunk of a half-spectrum), so each is copied into a pinned buffer on
    the host first. Two buffers alternate in each direction, so that filling
    one on the host overlaps the transfer of the other.
    """

    def __init__(self, dev: torch.device) -> None:
        self.dev = dev
        self.pinned = dev.type == "cuda"
        self._buffers: dict[tuple[str, int], torch.Tensor] = {}
        self._events: dict[tuple[str, int], torch.cuda.Event] = {}
        self._pending: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._turn = {"up": 0, "down": 0}

    def _slot(
        self, way: str, like: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[str, int]]:
        i = self._turn[way]
        self._turn[way] = 1 - i
        key = (way, i)
        event = self._events.get(key)
        if event is not None:
            event.synchronize()
        if way == "down" and i in self._pending:
            buffer, dst = self._pending.pop(i)
            dst.copy_(buffer)
        buf = self._buffers.get(key)
        n = like.numel()
        if buf is None or buf.numel() < n or buf.dtype != like.dtype:
            buf = torch.empty(n, dtype=like.dtype, pin_memory=True)
            self._buffers[key] = buf
        return buf[:n].view(like.shape), key

    def _record(self, key: tuple[str, int]) -> None:
        event = torch.cuda.Event()
        event.record()
        self._events[key] = event

    def upload(self, src: torch.Tensor, copy: bool = False) -> torch.Tensor:
        """`src` on `dev`; a copy of it if `copy`, else possibly `src` itself."""
        if src.device == self.dev:
            return src.clone() if copy else src
        if not (self.pinned and src.device.type == "cpu"):
            return src.to(self.dev, copy=True)
        buffer, key = self._slot("up", src)
        buffer.copy_(src)
        moved = buffer.to(self.dev, non_blocking=True)
        self._record(key)
        return moved

    def download(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        """Write `src`, on `dev`, into `dst`, possibly once a later call is made."""
        if dst.device == src.device or not (self.pinned and dst.device.type == "cpu"):
            dst.copy_(src)
            return
        buffer, key = self._slot("down", src)
        buffer.copy_(src, non_blocking=True)
        self._record(key)
        self._pending[key[1]] = (buffer, dst)

    def flush(self) -> None:
        """Complete every pending download."""
        for i in list(self._pending):
            self._events[("down", i)].synchronize()
            buffer, dst = self._pending.pop(i)
            dst.copy_(buffer)
