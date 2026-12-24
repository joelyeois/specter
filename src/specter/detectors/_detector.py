"""
The detector: the camera stage of image formation (`Detector`).

The detector's coincidence-loss model (:meth:`Detector.apply_coincidence`) is
an original, deliberately simplified spatial simulation -- it is not an
implementation of any published closed-form theory. For an analytical
treatment of the same phenomenon (exact mean/variance of recorded counts and
events versus incoming rate, via Roach's statistical-overlap model), and for
the DQE/SNR consequences, see the reference below. Note that such closed-form
per-pixel statistics carry no spatial-correlation information and therefore do
not by themselves reproduce the low-spatial-frequency dip that coincidence
loss imprints on a power spectrum.

References
----------
.. [1] Zambon, P. (2024). Modeling the impact of coincidence loss on count
   rate statistics and noise performance in counting detectors for imaging
   applications. *Frontiers in Physics*, 12, 1408430.
   https://doi.org/10.3389/fphy.2024.1408430
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from .._device_module import DeviceModule

from ..aberrations import FocalSpread
from ..arrays import center_crop, rfft_frequency_squared
from ..fft import fft2, ifft2
from ..arrays import fourier_crop_xy
from ..progress import track
from specter.options import AberrationModel, NoiseModel


# Bound the dense coincidence lookup to 8 MiB and, below, four cells per
# arriving electron. Sparse frames and tiny radii retain the sorting path.
_COINCIDENCE_MAX_DENSE_CELLS = 2**20

#: Pixels of counts simulated at once by `Detector._apply_coincidence`: all of
#: a particle's frames in one pass, a large micrograph one frame at a time.
_COINCIDENCE_FRAME_PIXELS = 2**22


#: Frame keys are drawn below this bound, so that a key plus the per-electron
#: fields stays inside int64.
_FRAME_KEY_BOUND = 2**62

#: Signed int64 spellings of the splitmix64 constants (Steele et al. 2014).
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15 - 2**64
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9 - 2**64
_SPLITMIX_M2 = 0x94D049BB133111EB - 2**64


def _shift_right(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 `x` (torch's ``>>`` is arithmetic)."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def _splitmix64(x: torch.Tensor) -> torch.Tensor:
    """The splitmix64 output function on int64, wrapping like uint64."""
    x = x + _SPLITMIX_GAMMA
    x = (x ^ _shift_right(x, 30)) * _SPLITMIX_M1
    x = (x ^ _shift_right(x, 27)) * _SPLITMIX_M2
    return x ^ _shift_right(x, 31)


def _electron_hash(
    frame_key: int | torch.Tensor,
    pixel: torch.Tensor,
    rank: torch.Tensor,
    stream: int,
) -> torch.Tensor:
    """
    A 64-bit hash of each electron's identity in its frame.

    An electron is named by its frame, the pixel it was counted in and its
    rank among that pixel's arrivals, so its random numbers do not depend on
    how many electrons any other pixel received. `stream` separates the
    draws one electron needs (fields of 4 bits, ranks of 16).
    """
    key = (pixel << 20) | (rank << 4) | stream
    return _splitmix64(_splitmix64(key ^ frame_key))


def _hash_uniform(h: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Uniform [0, 1) from the top 24 bits of a hash."""
    return _shift_right(h, 40).to(dtype) * (1.0 / 2**24)


#: Cost of one anisomag group's 2D transform relative to one image of the
#: batched 3D transform: a group's setpts-and-execute costs ~3 ms however few
#: images it holds, the 3D transform ~1 ms per image (300 px, H100). A batch
#: with more groups than images / 3 takes the batched path.
_ANISOMAG_GROUP_COST = 3

#: Accuracy of the batched anisomag transform. In single precision 1e-5 matches
#: the per-group transform's accuracy at 1e-6 (2.9e-5 against 2.3e-5 of a
#: float64 reference) and is faster; double precision is for references.
_ANISOMAG_BATCHED_EPS = {torch.float32: 1e-5, torch.float64: 1e-12}


def _pack_pairs(coeffs: torch.Tensor) -> torch.Tensor:
    """
    Pairs of real images' centred spectra as one, ``a + i b``, shape (ceil(B / 2), ...).

    A real image's interpolant is real, so the packed spectrum's interpolant
    has the first image's as its real part and the second's as its imaginary
    part. On an even axis that needs the coefficient at ``-n / 2`` shared
    equally with ``+n / 2``, or its interpolant is complex and leaks into the
    partner; the axis then has ``n + 1`` coefficients, about the same centre.
    The shared spectrum's interpolant is the real part of the original's.
    An odd last image is packed with zeros.
    """
    corner = coeffs[:, :1, :1]
    even = [size % 2 == 0 for size in coeffs.shape[1:]]
    for axis in (1, 2):
        if even[axis - 1]:
            edge = 0.5 * coeffs.narrow(axis, 0, 1)
            inner = coeffs.narrow(axis, 1, coeffs.shape[axis] - 1)
            coeffs = torch.cat([edge, inner, edge], dim=axis)
    if all(even):
        # Halving along both axes leaves a quarter on each corner. The real
        # part of the corner's wave needs a half on two opposite ones.
        signs = []
        for size in coeffs.shape[1:]:
            sign = torch.zeros(size, device=coeffs.device, dtype=coeffs.real.dtype)
            sign[0], sign[-1] = 1.0, -1.0
            signs.append(sign)
        coeffs = coeffs + 0.25 * corner * signs[0][:, None] * signs[1]
    if coeffs.shape[0] % 2:
        coeffs = torch.cat([coeffs, torch.zeros_like(coeffs[:1])])
    return coeffs[0::2] + 1j * coeffs[1::2]


def _warp_grouped(
    coeffs: torch.Tensor,
    groups: torch.Tensor,
    which: torch.Tensor,
    pix: torch.Tensor,
    c: torch.Tensor,
    box: torch.Tensor,
) -> torch.Tensor:
    """
    `Detector.anisomagnify`'s warp as one 2D transform per distinct matrix.

    Images sharing a matrix share their sample points, which are set once
    for the group, and go through the transform two at a time (`_pack_pairs`).
    """
    from ..nufft import sample_transform

    B, H, W = coeffs.shape
    out = torch.empty(B, H, W, device=coeffs.device, dtype=pix.dtype)
    for g, flat_matrix in enumerate(groups):
        idx = (which == g).nonzero().flatten()
        u = pix @ flat_matrix.reshape(2, 2).T + c  # where each output pixel samples
        # sum_m F[m] exp(+2 pi i m . u / box) is the transform at -u / box,
        # which is 1-periodic: wrapped into [-1/2, 1/2) for the NUFFT.
        q = -u / box
        vals = sample_transform(_pack_pairs(coeffs[idx]), q - torch.round(q))
        pairs = torch.stack([vals.real, vals.imag], dim=1).reshape(-1, H, W)
        out[idx] = pairs[: len(idx)] / (H * W)
    return out


def _warp_batched(
    coeffs: torch.Tensor,
    A: torch.Tensor,
    pix: torch.Tensor,
    c: torch.Tensor,
    box: torch.Tensor,
) -> torch.Tensor:
    """
    `Detector.anisomagnify`'s warp as one 3D transform over (image, y, x).

    The batch is padded to a power of two P, so that a changing batch size
    reuses a few cached plans. Along that axis the coefficients are replaced
    by their centred DFT divided by P; the transform at z-frequency ``-b / P``
    then sums them back to image ``b``'s own coefficients, exactly, and its
    (x, y) frequencies are that image's warped sample points.
    """
    from ..nufft import sample_transform

    B, H, W = coeffs.shape
    dtype, device = pix.dtype, pix.device
    P = 1 << max(B - 1, 0).bit_length()
    padded = torch.nn.functional.pad(coeffs, (0, 0, 0, 0, 0, P - B))
    grid = torch.fft.fftshift(torch.fft.fft(padded, dim=0), dim=0) / P
    u = torch.einsum("pj,bij->bpi", pix, A) + c  # (B, H W, 2)
    q = -u / box
    q = q - torch.round(q)
    qz = -torch.arange(B, device=device, dtype=dtype) / P
    qz = (qz - torch.round(qz))[:, None, None].expand(B, H * W, 1)
    freqs = torch.cat([q, qz], dim=-1).reshape(-1, 3)
    vals = sample_transform(grid, freqs, eps=_ANISOMAG_BATCHED_EPS[dtype])
    return vals.real.reshape(B, H, W) / (H * W)


class Detector(DeviceModule):
    """
    A detector module to apply detector noise to images.

    Dose and coincidence radius are not stored at construction time; they must be
    supplied per-batch via ``forward()``. This allows per-image randomisation of
    both quantities from the parent image generator.

    Parameters
    ----------
    pixel_size : float
        Pixel size in Å.
    aberration_model : str, optional
        Specifies aberration model to use. Options include 'nonlinear' and 'linear'.
        Default is 'nonlinear'.
    noise_model : str, optional
        Specifies noise model. Currently only 'poisson' available. Default is None
        (no noise applied).
    mtf : torch.Tensor, optional
        Modulation transfer function in Fourier space to apply to images.
        Must be normalised so ``MTF(0) == 1``; it is a pure blur and conserves
        total counts. Default is None (no MTF applied).
    dqe0 : float, optional
        Zero-frequency detective quantum efficiency, i.e. the fraction of
        incident electrons the detector records at all. Scales the expected
        electron count, so it reduces the mean *and* the shot noise
        consistently (thinning a Poisson process leaves a Poisson process).
        Default 1.0 (an ideal counter: every electron is recorded).

        Applied to the signal in :meth:`image`, so it takes effect regardless
        of ``noise_model`` -- it is a property of detection, not of noise.
        Use :func:`specter.detectors.dqe0_for_detector` to get the published
        value for a named detector.
    n_frames : int, optional
        Number of frames for dose-fractionated noise.
    progressbars : bool, optional
        Whether to show progress bars. Default True.
    oversample : int, optional
        How many times finer than the pixels the arriving wave's grid is; the
        intensity is formed there and Fourier-cropped to the pixel grid.
        Default 1.
    focal_spread : FocalSpread, optional
        Form the intensity as the incoherent sum over a Gaussian spread of
        defocus (partial temporal coherence) instead of ``|psi|^2`` at the
        nominal defocus; see :class:`~specter.aberrations.FocalSpread`. The
        arriving wave must then carry no Cc envelope. Default None.

    Notes
    -----
    ``mtf`` and ``dqe0`` are the two halves of a measured DQE curve and should
    be taken from the same detector: ``dqe0 = DQE(0)`` and
    ``MTF(k) = sqrt(DQE(k)/DQE(0))``. Setting one without the other silently
    mis-models the detector.

    References
    ----------
    .. [1] McMullan, G., Chen, S., Henderson, R., & Faruqi, A. R. (2009). Detective
       quantum efficiency of electron area detectors in electron microscopy.
       *Ultramicroscopy*, 109(9), 1126–1143.
       https://doi.org/10.1016/j.ultramic.2009.04.002
    """

    def __init__(
        self,
        pixel_size: float,
        aberration_model: AberrationModel = "nonlinear",
        noise_model: NoiseModel | None = None,
        mtf: torch.Tensor | None = None,
        dqe0: float = 1.0,
        n_frames: int | None = None,
        dose_weights: torch.Tensor | None = None,
        dose_weights_max_frequency: float | None = None,
        progressbars: bool = True,
        oversample: int = 1,
        focal_spread: FocalSpread | None = None,
    ):
        super().__init__()
        if not 0.0 < dqe0 <= 1.0:
            raise ValueError(f"dqe0 must be in (0, 1], got {dqe0}")
        if aberration_model not in ("nonlinear", "linear"):
            raise ValueError(
                f"aberration_model must be 'nonlinear' or 'linear', got "
                f"{aberration_model!r}"
            )
        self.pixel_size = pixel_size
        self.aberration_model = aberration_model
        self.noise_model = noise_model
        self.register_buffer("mtf", mtf, persistent=False)
        self.dqe0 = dqe0
        self.n_frames = n_frames
        if dose_weights is not None:
            # The weights' first dimension IS the motion-correction job's own
            # fractionation, so it is data and takes precedence over a config
            # value the same way a .cs file's pixel size, voltage and amplitude
            # contrast do. `n_frames` otherwise defaults to 40, which is a
            # convention rather than anything read from the movie -- EER stores
            # ~2100 hardware frames and the grouping is a processing choice.
            #
            # Getting this wrong is silent, not loud: `apply_coincidence` loops
            # over n_frames and indexes weights[i] while `_frame_weight_grids`
            # normalises by the weights' own count, so a mismatch applies a
            # prefix of the weights under the wrong normalisation and the
            # filter stops preserving the signal.
            weight_frames = int(dose_weights.shape[0])
            if n_frames is not None and weight_frames != int(n_frames):
                warnings.warn(
                    f"dose_weights carries {weight_frames} frames but "
                    f"n_frames={n_frames}; using {weight_frames}, since the "
                    "weights record the motion-correction job's own "
                    "fractionation. Set n_frames to match to silence this.",
                    stacklevel=2,
                )
            self.n_frames = weight_frames
        self.register_buffer("dose_weights", dose_weights, persistent=False)
        self.dose_weights_max_frequency = dose_weights_max_frequency
        self.progressbars = progressbars
        # The image is formed on the propagation grid, this many times finer
        # than the pixel grid, and sampled down here before the detector's
        # own response; see `imaging.ExitWave.apply_ctf`.
        self.oversample = oversample
        self.focal_spread = focal_spread

    def image(
        self, aberrated_exitwave: torch.Tensor, dose: torch.Tensor
    ) -> torch.Tensor:
        """
        Convert aberrated exit wave to detector image.

        Parameters
        ----------
        aberrated_exitwave : torch.Tensor
            Aberrated exit wave from microscope aberration module, shape (B, Y, X).
        dose : torch.Tensor
            Total dose per image in e⁻/Å², shape (B,). Used for CTF model
            scaling.

        Returns
        -------
        images : torch.Tensor
            Detector image. For the nonlinear model, returns intensity
            (squared magnitude). For the linear model, returns dose-scaled
            image.

        Notes
        -----
        ``dqe0`` is folded into the dose here rather than applied downstream:
        an electron that is never detected cannot contribute to the image, be
        blurred by the MTF, or block a neighbour via coincidence loss. Scaling
        the expected count is exactly equivalent to thinning the arrival
        process, so the shot noise stays correct once ``torch.poisson`` is
        applied later.
        """
        dose_per_pixel = dose * self.pixel_size**2 * self.dqe0  # (B,)
        if self.aberration_model == "nonlinear":
            images = dose_per_pixel[:, None, None] * self.intensity(aberrated_exitwave)
        elif self.aberration_model == "linear":
            images = dose_per_pixel[:, None, None] * (aberrated_exitwave + 1)
        return images

    def intensity(self, aberrated_exitwave: torch.Tensor) -> torch.Tensor:
        """
        The intensity an aberrated wave deposits, on the wave's own grid.

        ``|psi|^2``, or with a :class:`~specter.aberrations.FocalSpread` the
        incoherent sum of ``|psi|^2`` over the beam's spread of defocus. The
        one place a wave becomes an intensity, so every image path (and the
        frozen-exposure path, which sums intensities itself) agrees on it.

        Parameters
        ----------
        aberrated_exitwave : torch.Tensor
            Complex ``(..., Y, X)`` wave after the transfer function.

        Returns
        -------
        torch.Tensor
            Real ``(..., Y, X)``.
        """
        if self.focal_spread is None:
            return aberrated_exitwave.abs().square()
        return self.focal_spread.intensity(
            aberrated_exitwave, self.pixel_size / self.oversample, self.oversample
        )

    def anisomagnify(
        self, images: torch.Tensor, anisomag: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply anisotropic magnification to images, without interpolating them.

        Each image is resampled as ``out(x) = img(A (x - c) + c)`` about its
        centre ``c = ((W - 1) / 2, (H - 1) / 2)``, with ``A`` the matrix in
        `torch.nn.functional.affine_grid`'s normalised coordinates (the
        convention the matrices from `specter.io` are written in) taken to
        pixels. ``img`` between pixels is the image's own trigonometric
        interpolant, ``sum_k F[k] exp(2 pi i k . u) / (H W)`` over its DFT
        coefficients ``F``, evaluated at every warped position ``u`` at once by
        a type-2 NUFFT (`specter.nufft.sample_transform`). That is exact for a
        band-limited image and differentiable in it.

        Parameters
        ----------
        images : torch.Tensor
            Real images, shape (B, H, W).
        anisomag : torch.Tensor
            2x2 anisotropic magnification matrix for each image in batch,
            shape (B, 2, 2), acting on (x, y).

        Returns
        -------
        magnified_images : torch.Tensor
            Images after anisotropic magnification, shape (B, H, W).

        Notes
        -----
        A bilinear resampling of the pixel grid (``grid_sample``, used until
        2026-10-18) attenuates a frequency ``f`` by ``|1 - t + t exp(2 pi i
        f)|`` at a fractional offset ``t``, about 0.16 at ``f = 0.45`` cycles
        per pixel and ``t = 0.5``. Under a 0.9% magnification anisotropy those
        offsets reach a pixel across a large particle and vary over it, so
        the near-Nyquist signal of an inverse problem's prediction was damped
        in a way its map could not absorb. On EMPIAR-10551 (0.781 A/px)
        replacing it moved Ghostbuster's half-map resolution from 1.660 to
        1.616 A, and on EMPIAR-12391 from 2.221 to 2.185 A.

        Images that share a matrix share their sample points, so each such
        group is one 2D transform. A batch whose images carry many matrices
        (CryoSPARC refines one per exposure group: 226 in a batch of 256 on
        EMPIAR-13202) is instead one 3D transform over (image, y, x), which
        is the same sum: a DFT along the batch axis makes the image index a
        frequency, and evaluating at ``-b / B`` reads out image ``b`` exactly.
        That replaces a setpts-and-execute per group, whose fixed cost
        dominated the step, with one per batch: 262 ms against 689 ms forward
        plus backward for that batch on an H100, at the same accuracy
        (2.9e-5 against 2.3e-5 of a float64 reference). Its cost is per
        image rather than per group, so few groups keep the 2D transforms.

        The interpolant is periodic, so what the warp moves past one edge of
        the box re-enters at the other. Sampling the image's discrete-space
        transform at ``A^-T k`` instead would treat the image as zero outside
        the box, and the box edge then rings across the whole image. The
        image mean is removed before the transform and restored after it, so
        the NUFFT's error, which is relative to the total norm, is set by the
        fluctuation rather than by the mean.

        References
        ----------
        .. [1] Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of
           high-order aberrations and anisotropic magnification from cryo-EM data
           sets in *RELION*-3.1. *IUCrJ*, 7(2), 253–267.
           https://doi.org/10.1107/S2052252520000081
        """
        with torch.autocast(images.device.type, enabled=False):
            x = images if images.dtype == torch.float64 else images.float()
            dtype, device = x.dtype, x.device
            _, H, W = x.shape
            mean = x.mean(dim=(-2, -1), keepdim=True)
            # Centred DFT coefficients: index n holds frequency n - (H//2, W//2)
            # cycles per box, sample_transform's own phase origin.
            coeffs = torch.fft.fftshift(torch.fft.fft2(x - mean), dim=(-2, -1))
            yy, xx = torch.meshgrid(
                torch.arange(H, device=device, dtype=dtype),
                torch.arange(W, device=device, dtype=dtype),
                indexing="ij",
            )
            c = torch.tensor([(W - 1) / 2, (H - 1) / 2], device=device, dtype=dtype)
            pix = torch.stack([xx.flatten(), yy.flatten()], dim=-1) - c  # (x, y)
            # affine_grid's normalised coordinate is (pixel - c) / (W / 2, H / 2):
            # the same matrix in pixels is D A D^-1.
            D = torch.tensor([W / 2, H / 2], device=device, dtype=dtype)
            A = anisomag.to(device=device, dtype=dtype)
            A = D[:, None] * A / D[None, :]
            box = torch.tensor([W, H], device=device, dtype=dtype)
            groups, which = torch.unique(A.reshape(-1, 4), dim=0, return_inverse=True)
            if len(groups) * _ANISOMAG_GROUP_COST > x.shape[0]:
                out = _warp_batched(coeffs, A, pix, c, box)
            else:
                out = _warp_grouped(coeffs, groups, which, pix, c, box)
            return (out + mean).to(images.dtype)

    def add_mtf(self, images: torch.Tensor, mtf: torch.Tensor) -> torch.Tensor:
        """
        Apply modulation transfer function (MTF) to images.

        Parameters
        ----------
        images : torch.Tensor
            Input images.
        mtf : torch.Tensor
            Modulation transfer function in Fourier space.

        Returns
        -------
        filtered_images : torch.Tensor
            Real-valued images after MTF application.
        """
        return torch.real(ifft2(fft2(images) * mtf))

    def forward(
        self,
        aberrated_exitwave: torch.Tensor,
        dose: torch.Tensor,
        coincidence_radius: torch.Tensor,
        anisomag: torch.Tensor | None = None,
        nxy: int | None = None,
        seeds: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """
        Simulate detection process: conversion to intensity, magnification, MTF, and noise.

        Parameters
        ----------
        aberrated_exitwave : torch.Tensor
            Aberrated exit wave from microscope aberration module.
        dose : torch.Tensor
            Total dose per image in e⁻/Å², shape (B,).
        coincidence_radius : torch.Tensor
            Coincidence radius per image in pixels, shape (B,).
        anisomag : torch.Tensor, optional
            Anisotropic magnification matrices.
        nxy : int, optional
            Output image size in pixels. If provided, center-crops the image.
        seeds : sequence of int, optional
            One RNG seed per image for the noise draws, see
            :meth:`detect_expected_counts`.

        Returns
        -------
        images : torch.Tensor
            Simulated images after detection.
        """
        images = self.image(aberrated_exitwave, dose)
        return self.detect_expected_counts(
            images, dose, coincidence_radius, anisomag, nxy, seeds=seeds
        )

    def from_intensity(
        self,
        intensity: torch.Tensor,
        dose: torch.Tensor,
        coincidence_radius: torch.Tensor,
        anisomag: torch.Tensor | None = None,
        nxy: int | None = None,
    ) -> torch.Tensor:
        """Detect an incoherent, dose-averaged intensity (vacuum intensity = 1).

        Used after integrating frozen configurations. Does not take a square
        root or invent a coherent wave. DQE, pixel area and dose enter once.
        """
        if intensity.is_complex() or intensity.ndim != 3:
            raise ValueError("intensity must be real with shape (B,Y,X)")
        if not torch.isfinite(intensity).all() or (intensity < 0).any():
            raise ValueError("intensity must be finite and nonnegative")
        images = intensity * (dose * self.pixel_size**2 * self.dqe0)[:, None, None]
        return self.detect_expected_counts(
            images, dose, coincidence_radius, anisomag, nxy
        )

    def detect_expected_counts(
        self,
        images: torch.Tensor,
        dose: torch.Tensor,
        coincidence_radius: torch.Tensor,
        anisomag: torch.Tensor | None = None,
        nxy: int | None = None,
        seeds: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Apply spatial detector response and sampling to expected counts.

        Input counts already include dose, pixel area and detection efficiency.
        Noise is drawn only here, after configuration integration. With
        `seeds`, one per image, each image's draws come from its own
        generator seeded to its entry, so they depend on nothing but that
        seed -- not on the batch it arrived in or on what was drawn before.
        Without, every draw comes from the global RNG.
        """
        # The intensity on the propagation grid, sampled to the pixel grid:
        # a band-limited (Fourier) crop, since the camera's measured MTF
        # already carries the pixel aperture. Before anything that is defined
        # on the pixel grid (crop size, magnification, MTF, noise).
        if self.oversample > 1:
            images = fourier_crop_xy(images, images.shape[-1] // self.oversample)

        # Set default crop size
        if nxy is None:
            nxy = images.shape[2]

        # Crop if needed
        if nxy != images.shape[2]:
            images = center_crop(images, nxy, dim=(-2, -1))

        # Apply anisomagnification
        if anisomag is not None:
            images = self.anisomagnify(images, anisomag)

        # Apply detector MTF -- deliberately BEFORE the Poisson draw below, which is
        # what makes this a COUNTING detector. `apply_coincidence` samples arrivals and
        # deposits one count per surviving electron into one pixel, so the recorded
        # noise is white however wide the MTF is: a Poisson point process whose points
        # are independently displaced is still a Poisson point process. The blur lives
        # in the ensemble mean (hence MTF < 1) and not in any single event. That is the
        # right model for K2/K3/Falcon counting mode -- every MTF bundled in
        # detectors/_catalogue.py is a counting-mode curve -- and it is the published behaviour:
        # a counting detector's NPS is flat "due to the counting mode which assigns
        # detected electrons to single pixels" (Ruskin, Yu & Grigorieff 2013,
        # J. Struct. Biol. 184, 385-393).
        #
        # Do not "fix" this ordering. Drawing the noise first and blurring afterwards
        # models an INTEGRATING sensor, where one electron's charge cloud really is
        # split between neighbouring pixels, so the noise carries the kernel and NPS
        # becomes proportional to MTF^2 (ibid., Eq. 11). That is a different camera,
        # not a bug fix, and it is only self-consistent alongside the Landau/Swank
        # spread of deposited charge and the removal of coincidence loss, which is a
        # failure of the event finder and has no meaning without one.
        if self.mtf is not None:
            images = self.add_mtf(images, self.mtf)

        if self.noise_model is None:
            return images
        # One host transfer per argument for the whole batch rather than two
        # `.item()` syncs per image, and the frame-weight grids built once:
        # every image in the batch shares their shape and device.
        radii = coincidence_radius.tolist()
        weights = (
            self._frame_weight_grids(
                (int(images.shape[-2]), int(images.shape[-1])), images.device
            )
            if self.noise_model == "poisson"
            else None
        )
        if seeds is None:
            generators: list[torch.Generator | None] = [None] * len(radii)
        else:
            if len(seeds) != len(radii):
                raise ValueError(
                    f"{len(seeds)} seeds for {len(radii)} images: pass one per image"
                )
            generators = [
                torch.Generator(device=images.device).manual_seed(int(s)) for s in seeds
            ]
        return torch.stack(
            [
                self._apply_coincidence(img, r, weights, generator=g)
                for img, r, g in zip(images, radii, generators)
            ]
        )

    def apply_detector_physics(
        self,
        intensity_map: torch.Tensor,
        pixel_size: float,
        dose_per_angstrom_sq_per_frame: float,
        coinc_radius_pixels: float = 0.6,
        generator: torch.Generator | None = None,
        frame_key: int | None = None,
    ) -> torch.Tensor:
        """
        Simulates a single frame of a Direct Electron Detector (DED), using a
        randomized square-cell grid to suppress coincident arrivals.

        Parameters
        ----------
        intensity_map : torch.Tensor
            2D Tensor (normalized psi^2 from multislice).
        pixel_size : float
            Size of one pixel in Å.
        dose_per_angstrom_sq_per_frame : float
            Physical dose in this single frame, in e⁻/Å² (the image total
            divided by ``n_frames``).
        coinc_radius_pixels : float, optional
            Effective coincidence exclusion radius in pixels -- see
            :meth:`apply_coincidence` for the definition and calibration.
        generator : torch.Generator, optional
            RNG the frame's key is drawn from when `frame_key` is not given,
            on `intensity_map`'s device. Default the global RNG.
        frame_key : int, optional
            The frame's own key in ``[0, 2**62)``. Every draw of the frame
            derives from it: the grid's size and shift and the counts from a
            generator seeded with it, and each electron's sub-pixel jitter
            and its place in the coincidence order from a hash of the key,
            its pixel and its rank there. A count that changes in one pixel
            (the forward pass is not bit-reproducible, and a Poisson draw
            rounds that to whole counts) therefore changes the draws of that
            pixel's electrons alone, not of every electron after it. On CUDA
            the Poisson draw is per element, so the counts of the other
            pixels are unchanged too; the CPU's draw is sequential and moves
            the counts after the flip.

        Notes
        -----
        The suppression grid's cell side is ``r * sqrt(pi)`` so that the cell
        *area* equals ``pi * r**2``, i.e. the area of the exclusion disc of
        radius ``r``. Since the electron-loss rate depends on the exclusion
        *area* (not on the cell's shape), this makes ``coinc_radius_pixels``
        numerically equivalent to the radius of a true pairwise exclusion
        disc, rather than a shape-specific grid parameter. Verified against an
        exact O(n^2) pairwise implementation: the fitted effective area of
        this rule matches ``pi * r**2`` to within 0.4% over r = 1-3 px, and
        the pairwise rule to within 0.2% -- see
        ``tests/test_detector_coincidence.py``.

        Resolving exclusion per cell also keeps coincidence *locally bounded*:
        it cannot chain transitively across the frame the way a pairwise
        connected-component rule does, which is what keeps the model stable at
        the high dose rates it was calibrated against.
        """
        device = intensity_map.device
        if frame_key is None:
            frame_key = int(
                torch.randint(
                    _FRAME_KEY_BOUND, (1,), device=device, generator=generator
                ).item()
            )
        return self._detector_frames(
            intensity_map,
            pixel_size,
            dose_per_angstrom_sq_per_frame,
            coinc_radius_pixels,
            [frame_key],
        )[0]

    def _detector_frames(
        self,
        intensity_map: torch.Tensor,
        pixel_size: float,
        dose_per_angstrom_sq_per_frame: float,
        coinc_radius_pixels: float,
        frame_keys: list[int],
    ) -> torch.Tensor:
        """
        Several frames of :meth:`apply_detector_physics` at once.

        Each frame keeps its own generator, seeded with its key, for the
        three draws that use one (the cell size, the grid shift and the
        counts), so every frame is what :meth:`apply_detector_physics` makes
        with that key. The steps that follow the draws run once over the
        electrons of all the frames, which removes a host synchronisation
        and some forty small kernel launches per frame.

        Parameters
        ----------
        intensity_map : torch.Tensor
            2D tensor, normalised to sum to one.
        pixel_size : float
            Size of one pixel in Å.
        dose_per_angstrom_sq_per_frame : float
            Physical dose in each frame, in e⁻/Å².
        coinc_radius_pixels : float
            Coincidence exclusion radius in pixels.
        frame_keys : list of int
            One key in ``[0, 2**62)`` per frame.

        Returns
        -------
        torch.Tensor
            ``(len(frame_keys), H, W)`` counts.
        """
        device = intensity_map.device
        generators = [
            torch.Generator(device=device).manual_seed(int(k)) for k in frame_keys
        ]

        if coinc_radius_pixels <= 0.0:
            # No coincidence cells: each frame is its Poisson draw alone. Also
            # the only safe path here -- a zero cell side divides by zero
            # below, and a zero pad crops the frame to nothing.
            h, w = intensity_map.shape
            dose_per_pixel = dose_per_angstrom_sq_per_frame * (pixel_size**2)
            return torch.stack(
                [
                    torch.poisson(intensity_map * (dose_per_pixel * h * w), generator=g)
                    for g in generators
                ]
            )

        # Nominal cell side, chosen so cell area == pi*r^2 (see Notes of
        # apply_detector_physics).
        cell_size_nominal = coinc_radius_pixels * math.sqrt(math.pi)

        # 0. Pad map to avoid edge artifacts (a few cell widths)
        pad = int(np.ceil(cell_size_nominal * 3))
        orig_h, orig_w = intensity_map.shape
        # Use reflect padding to keep intensity levels consistent at the edge
        intensity_map = F.pad(
            intensity_map.unsqueeze(0).unsqueeze(0),
            (pad, pad, pad, pad),
            mode="reflect",
        ).squeeze()
        det_h, det_w = intensity_map.shape
        n = len(frame_keys)

        # 1. Convert physical dose to expected electron count
        # Use original (unpadded) dimensions: Poisson-per-pixel sampling means
        # padded pixels inflate the per-pixel lambda in the original region.
        dose_per_pixel = dose_per_angstrom_sq_per_frame * (pixel_size**2)
        total_expected = dose_per_pixel * orig_h * orig_w
        lambda_map = intensity_map * total_expected

        # 2. Each frame's draws, from its own generator, in the order a single
        # frame makes them: its fixed-size draws first, so that none of them
        # depends on how many electrons arrive. A slight randomization of the
        # cell size mimics detector variation, and a random shift keeps the
        # grid from "locking" onto specific pixels.
        sizes, shifts, frame_counts = [], [], []
        for g in generators:
            size = cell_size_nominal * (
                1 + 0.05 * torch.randn(1, device=device, generator=g)
            ).clamp(0.8, 1.2)
            shifts.append((torch.rand(2, device=device, generator=g) - 0.5) * size)
            sizes.append(size)
            frame_counts.append(torch.poisson(lambda_map, generator=g))
        cell_size = torch.cat(sizes)
        shift = torch.stack(shifts)
        counts = torch.stack(frame_counts)

        # pixels that received electrons, frame by frame in row-major order
        fi, iy, ix = torch.nonzero(counts, as_tuple=True)
        n_per_pixel = counts[fi, iy, ix].long()

        # total electrons
        n_e = int(n_per_pixel.sum().item())
        if n_e == 0:
            return torch.zeros(
                (n, orig_h, orig_w), dtype=intensity_map.dtype, device=device
            )

        # Each electron's frame, pixel and rank among that pixel's arrivals:
        # its identity, which its random numbers are hashed from.
        pixel = (iy * det_w + ix).repeat_interleave(n_per_pixel, output_size=n_e)
        first_of_pixel = (n_per_pixel.cumsum(0) - n_per_pixel).repeat_interleave(
            n_per_pixel, output_size=n_e
        )
        rank = torch.arange(n_e, device=device) - first_of_pixel
        frame = fi.repeat_interleave(n_per_pixel, output_size=n_e)
        ix = ix.repeat_interleave(n_per_pixel, output_size=n_e)
        iy = iy.repeat_interleave(n_per_pixel, output_size=n_e)
        key = torch.tensor(frame_keys, dtype=torch.long, device=device)[frame]

        coords = torch.stack([ix.float(), iy.float()], dim=1)

        # 3. sub-pixel jitter, and assignment to coincidence grid cells
        jitter = torch.stack(
            [
                _hash_uniform(_electron_hash(key, pixel, rank, s), coords.dtype)
                for s in (0, 1)
            ],
            dim=1,
        )
        coords += jitter
        shifted_coords = coords + shift[frame]
        size_e = cell_size[frame]

        # Calculate cell coordinates
        cell_x = (shifted_coords[:, 0] / size_e).floor().long()
        cell_y = (shifted_coords[:, 1] / size_e).floor().long()

        # The random shift moves coordinates by at most half a cell, so
        # cell indices start at -1. Bound the other end using the smallest
        # allowed cell width; this avoids a GPU scalar read to size the lookup.
        grid_w = math.ceil(det_w / (cell_size_nominal * 0.8)) + 2
        grid_h = math.ceil(det_h / (cell_size_nominal * 0.8)) + 2
        n_cells = grid_w * grid_h
        # Which of a cell's arrivals is recorded: the one with the lowest
        # priority, a random 64-bit key per electron, which picks uniformly
        # among them as a random permutation would. Two equal keys in one
        # cell (odds ~n^2 / 2**64) would both be kept by the dense lookup and
        # one of them by the sort; either way each frame's cells are its own.
        priority = _electron_hash(key, pixel, rank, 2)
        if n * n_cells <= min(_COINCIDENCE_MAX_DENSE_CELLS, 4 * n_e):
            cell_id = frame * n_cells + (cell_y + 1) * grid_w + (cell_x + 1)
            lowest = torch.full(
                (n * n_cells,),
                torch.iinfo(torch.long).max,
                dtype=torch.long,
                device=device,
            )
            lowest.scatter_reduce_(
                0, cell_id, priority, reduce="amin", include_self=True
            )
            # Deposit zero for rejected arrivals to avoid a dynamic boolean
            # gather and its CUDA synchronization.
            weights = (lowest[cell_id] == priority).to(intensity_map.dtype)
            coords_kept, frame_kept = coords, frame
        else:
            # Memory scales with arrivals here, even when tiny radii imply
            # billions of mostly empty cells: sort by priority, then stably
            # by cell, and keep each cell's first.
            cx_min, cy_min = cell_x.min(), cell_y.min()
            occupied_grid_w = (cell_x.max() - cx_min) + 1
            occupied_grid_h = (cell_y.max() - cy_min) + 1
            cell_id = (
                frame * (occupied_grid_w * occupied_grid_h)
                + (cell_y - cy_min) * occupied_grid_w
                + (cell_x - cx_min)
            )
            by_priority = torch.argsort(priority)
            sort_idx = by_priority[torch.argsort(cell_id[by_priority], stable=True)]
            sorted_cell_id = cell_id[sort_idx]
            is_first = torch.ones(n_e, dtype=torch.bool, device=device)
            is_first[1:] = sorted_cell_id[1:] != sorted_cell_id[:-1]
            coords_kept = coords[sort_idx][is_first]
            frame_kept = frame[sort_idx][is_first]
            weights = torch.ones(
                len(coords_kept), dtype=intensity_map.dtype, device=device
            )

        # 5. Bin into detector pixels
        ix_f = coords_kept[:, 0].long().clamp(0, det_w - 1)
        iy_f = coords_kept[:, 1].long().clamp(0, det_h - 1)
        flat_idx = frame_kept * (det_h * det_w) + iy_f * det_w + ix_f
        pixels = torch.zeros(
            n * det_h * det_w, dtype=intensity_map.dtype, device=device
        )
        pixels.scatter_add_(0, flat_idx, weights)

        return pixels.reshape(n, det_h, det_w)[:, pad:-pad, pad:-pad]

    def apply_coincidence(
        self, img: torch.Tensor, dose: float, coincidence_radius: float
    ) -> torch.Tensor:
        """
        Apply dose-fractionated Poisson + coincidence.

        Parameters
        ----------
        img : torch.Tensor
            Total-dose image, shape (H, W).
        dose : float
            Total dose for this image in e⁻/Å². Unused: the expected counts
            per frame are derived from ``img`` itself, which already carries
            the dose. Kept for the callers that pass it positionally.
        coincidence_radius : float
            Effective coincidence exclusion radius in pixels: within a single
            readout frame, an arriving electron is lost if it lands inside the
            exclusion area (``pi * r**2``) of one already recorded. If <= 0,
            plain Poisson noise is applied with no coincidence loss.

            This is a *physical* radius -- the lateral scale over which one
            electron's charge cloud renders the detector unable to resolve a
            second arrival -- so it converts directly to real units by
            multiplying by the detector's physical pixel pitch.

        Returns
        -------
        final_image : torch.Tensor
            Simulated image after dose-fractionated noise and coincidence.

        Notes
        -----
        Calibrated against beam-only Falcon 4i micrographs spanning
        0.15-31.29 e-/px/s: ``coincidence_radius = 2.0`` px (28 um at the
        4096^2 sensor's 14 um pitch), listed as
        ``specter.detectors.EXCLUSION_RADIUS_PX["falcon4i_300kv"]``. The
        radius follows from the noise power spectrum alone. For flat
        illumination the low-frequency noise power divided by the mean count
        is ``1 - pi * r**2 * m``, with ``m`` the counts per pixel per frame,
        and the measured spectra give ``r = 2.0`` px independently of the
        reported dose. With the counting efficiency modelled explicitly as
        ``dqe0=0.92``, the same radius reproduces the detected-electron yield
        to ~3% RMSE across the full dose range
        (``manuscript/coincidence-loss-exp.ipynb``). The radius was fitted
        with DQE(0) applied separately and must be used with it. The radius
        is a property of the camera unit and its counting configuration, so
        treat this value as a prior and re-calibrate from beam-only or
        empty-ice frames when a dataset provides them.

        This is a deliberately simplified, *locally bounded* model: exclusion
        is resolved per grid cell, so coincidence cannot chain transitively
        across the frame. Roach-style statistical-overlap models (see the
        module docstring's Zambon reference) instead merge any connected chain
        of overlapping events into one, which is a good description at low
        flux but percolates into a single frame-spanning cluster at the
        higher dose rates measured here.

        The radius is a true exclusion radius: the suppression grid's cell
        side is ``r * sqrt(pi)``, so the cell area, and with it the effective
        exclusion area, is ``pi * r**2`` (see
        :meth:`apply_detector_physics`).

        References
        ----------
        .. [1] Li, X., Zheng, S. Q., Egami, K., Agard, D. A., & Cheng, Y. (2013).
           Influence of electron dose rate on electron counting images recorded
           with the K2 camera. *Journal of Structural Biology*, 184(2), 251–260.
           https://doi.org/10.1016/j.jsb.2013.08.005
        .. [2] McMullan, G., Faruqi, A. R., Clare, D., & Henderson, R. (2014).
           Comparison of optimal performance at 300 keV of three direct electron
           detectors for use in low dose electron microscopy. *Ultramicroscopy*,
           147, 156–163. https://doi.org/10.1016/j.ultramic.2014.08.002
        .. [3] Zambon, P. (2024). Modeling the impact of coincidence loss on count rate
           statistics and noise performance in counting detectors for imaging
           applications. *Frontiers in Physics*, 12, 1408430.
           https://doi.org/10.3389/fphy.2024.1408430
        """
        if self.noise_model != "poisson":
            return img
        weights = self._frame_weight_grids(
            (int(img.shape[-2]), int(img.shape[-1])), img.device
        )
        return self._apply_coincidence(img, coincidence_radius, weights)

    def _apply_coincidence(
        self,
        img: torch.Tensor,
        coincidence_radius: float,
        weights: torch.Tensor | None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Body of :meth:`apply_coincidence`, with the frame-weight grids given.

        Parameters
        ----------
        img : torch.Tensor
            Total-dose image, shape (H, W).
        coincidence_radius : float
            Coincidence exclusion radius in pixels.
        weights : torch.Tensor or None
            ``self._frame_weight_grids(img.shape, img.device)``, hoisted so a
            batch builds it once rather than once per image.
        generator : torch.Generator, optional
            RNG for every draw, on `img`'s device. Default the global RNG.

        Returns
        -------
        torch.Tensor
            Simulated image after dose-fractionated noise and coincidence.
        """
        if self.noise_model != "poisson":
            return img

        if coincidence_radius <= 0.0 and self.dose_weights is None:
            return torch.poisson(torch.clamp(img, min=0.0), generator=generator)

        if self.n_frames is None:
            raise ValueError(
                "n_frames must be set on the Detector to apply dose-fractionated "
                "coincidence loss (coincidence_radius > 0)."
            )
        n_frames = self.n_frames

        # Clamp before normalizing, matching the coincidence_radius<=0 branch
        # above -- otherwise any negative pixel survives the division below.
        img = torch.clamp(img, min=0.0)
        img_sum = img.sum()
        # Both scalars in one host transfer. The effective dose is divided on
        # the device, in the image's own precision, exactly as before.
        img_sum_host, dose_effective = torch.stack(
            [img_sum, img_sum / (self.pixel_size**2 * img.shape[0] * img.shape[1])]
        ).tolist()
        if img_sum_host <= 0.0:
            # No expected electrons anywhere (e.g. an all-zero specimen
            # volume -- can happen with scattering_model="ctf", which has no
            # vacuum baseline, unlike multislice's exp(i*sigma*dz*V) == 1 at
            # V=0). img / img_sum would be 0/0 = NaN here; the physically
            # correct output for zero expected signal is a blank frame.
            return torch.zeros_like(img)
        intensity_map = img / img_sum

        # dose_effective above is derived from img_sum so that the radius>0
        # path agrees with torch.poisson(img) at radius=0: both correctly
        # account for real electron absorption from alpha (imaginary
        # potential), and B-factor attenuation is treated consistently across
        # both paths.

        # One key per frame, drawn together: the frames' own draws then cannot
        # shift one another's.
        frame_keys = torch.randint(
            _FRAME_KEY_BOUND, (n_frames,), device=img.device, generator=generator
        ).tolist()
        final_image = torch.zeros_like(img)
        accum_k = None
        # Frames are simulated a chunk at a time, as many as keep the chunk's
        # padded counts near _COINCIDENCE_FRAME_PIXELS: every frame of a
        # particle at once, one frame of a full micrograph. Each frame is then
        # added in order, as one frame at a time would add it.
        chunk = max(1, _COINCIDENCE_FRAME_PIXELS // (img.shape[0] * img.shape[1]))
        for start in track(
            range(0, n_frames, chunk),
            description="Applying coincidence loss",
            transient=True,
            disable=not (self.progressbars),
        ):
            keys = frame_keys[start : start + chunk]
            frames = self._detector_frames(
                intensity_map,
                self.pixel_size,
                dose_effective / n_frames,
                coincidence_radius,
                keys,
            )
            for j, frame in enumerate(frames):
                i = start + j
                if weights is None:
                    final_image += frame
                else:
                    # Sum the frames in Fourier space under the exposure
                    # filter's own per-frequency weights, rather than adding
                    # them equally. Every frame carries the same expected
                    # signal, so weights normalised to sum to n_frames leave
                    # the signal untouched and multiply the noise POWER by
                    # sum(w^2)/n_frames -- the rising floor a
                    # signal-preserving dose weighting leaves behind, and the
                    # one thing `dose_envelope` cannot express, since it
                    # attenuates the signal and leaves the noise white.
                    f = torch.fft.rfft2(frame)
                    accum_k = (
                        f * weights[i] if accum_k is None else accum_k + f * weights[i]
                    )
        if accum_k is not None:
            final_image = torch.fft.irfft2(accum_k, s=tuple(img.shape[-2:]))

        return final_image

    def _frame_weight_grids(
        self, shape: tuple[int, int], device: torch.device
    ) -> torch.Tensor | None:
        """
        Per-frame, per-frequency weights on this image's rfft2 grid.

        `dose_weights` is stored as ``(n_frames, n_bins)`` over a radial axis
        running to the Nyquist **of the movie it was computed on**, which is
        not in general the Nyquist of the particles. Super-resolution and EER
        movies are the usual case: EMPIAR-11377's Falcon 4i weights span twice
        the Nyquist of its 0.731 A/px particles, so reading them as if the
        axis ended at the particles' own Nyquist stretches the steep half of
        the curve across the whole measurable band and overstates the noise
        gain threefold (6.76x against a measured 2.22x at 0.9 Nyquist).

        `dose_weights_max_frequency` is the frequency its last bin sits at,
        in 1/Angstrom, so the mapping is done in absolute frequency and a
        stack downsampled or Fourier-cropped after motion correction still
        gets the weights that apply at the frequencies it kept.
        :func:`~specter.io.load_dose_weights` derives it from the job's own
        files. Without it the axis is assumed to end at the image's Nyquist,
        which is right only by coincidence.

        Parameters
        ----------
        shape : tuple of int
            Image shape ``(Y, X)``.
        device : torch.device
            Device for the returned grids.

        Returns
        -------
        torch.Tensor or None
            Shape ``(n_frames, Y, X // 2 + 1)``, normalised so the weights at
            each frequency sum to ``n_frames``; None when no weights are set.
        """
        if self.dose_weights is None:
            return None
        w = self.dose_weights.to(device).float()
        n_frames, n_bins = w.shape
        # Fraction of the WEIGHTS' Nyquist, which is what the radial axis
        # indexes -- not the image's, when the two differ.
        # Absolute frequency, in 1/Angstrom, mapped onto the weights' own
        # axis. Keying on frequency rather than on a fraction of somebody's
        # Nyquist is what makes a later crop or downsample harmless.
        k = torch.sqrt(rfft_frequency_squared(shape, device=device)) / self.pixel_size
        max_freq = self.dose_weights_max_frequency
        if max_freq is None:
            max_freq = 1.0 / (2.0 * self.pixel_size)
        r = k / max_freq
        idx = torch.clamp((r * (n_bins - 1)).round().long(), 0, n_bins - 1)
        grids = w[:, idx.reshape(-1)].reshape(n_frames, *idx.shape)
        total = grids.sum(dim=0, keepdim=True).clamp(min=1e-12)
        return grids * (n_frames / total)
