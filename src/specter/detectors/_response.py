"""
`DetectorResponse`: a camera the catalogue does not hold, given by its MTF
and its DQE(0).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

__all__ = ["DetectorResponse"]

#: How far ``mtf(0)`` may be from 1. Wide enough for a measured table's
#: rounding, and narrow enough to refuse sqrt(DQE(k)) left unnormalised for
#: any DQE(0) below 0.98.
_DC_TOLERANCE = 0.01


@dataclass(frozen=True)
class DetectorResponse:
    """
    A counting detector of your own, for ``detector=`` in `Image.detect`.

    Parameters
    ----------
    mtf : callable, optional
        The modulation transfer function: takes a tensor of spatial
        frequencies in cycles per physical pixel (0.5 is Nyquist, and the
        corners of the image's transform reach 0.71) and returns the MTF at
        each, a tensor of the same shape. It must be 1 at zero frequency.
        Written in PyTorch, it carries gradients to its own parameters.
        Default None, no blur.
    dqe0 : float, optional
        The zero-frequency DQE, in (0, 1]: the fraction of the electrons the
        detector counts. Default 1.0.

    Notes
    -----
    The two halves of a measured DQE curve are ``dqe0 = DQE(0)`` and
    ``MTF(k) = sqrt(DQE(k) / DQE(0))``. They stay separate because they act
    differently: DQE(0) thins the electrons, which lowers signal and noise
    together, and the MTF blurs the expected counts alone.

    The noise remains that of a counting camera, Poisson with optional
    coincidence loss.

    Examples
    --------
    >>> camera = DetectorResponse(lambda f: torch.sinc(f), dqe0=0.9)
    >>> counts = image.detect(exposure, detector=camera)  # doctest: +SKIP
    """

    mtf: Callable[[torch.Tensor], torch.Tensor] | None = None
    dqe0: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.dqe0 <= 1.0:
            raise ValueError(f"dqe0 must be in (0, 1], got {self.dqe0}")
        if self.mtf is None:
            return
        if not callable(self.mtf):
            raise TypeError(
                "mtf must be a function of spatial frequency, not "
                f"{type(self.mtf).__name__}; DetectorResponse.from_table takes a "
                "measured curve"
            )
        dc = float(self._evaluate(torch.zeros(1)).detach())
        if not abs(dc - 1.0) <= _DC_TOLERANCE:
            raise ValueError(
                f"the MTF must be 1 at zero frequency, got {dc:.3g}; divide it by "
                "that value, and give a counting efficiency as dqe0"
            )

    @classmethod
    def from_table(
        cls,
        frequencies: Sequence[float] | np.ndarray | torch.Tensor,
        mtf: Sequence[float] | np.ndarray | torch.Tensor,
        dqe0: float = 1.0,
    ) -> DetectorResponse:
        """
        From a measured curve, interpolated linearly.

        Parameters
        ----------
        frequencies : array-like
            Increasing spatial frequencies in cycles per physical pixel, as
            in a RELION MTF file (``rlnResolutionInversePixel``).
        mtf : array-like
            The MTF at each. Beyond either end of the table the end value
            holds.
        dqe0 : float, optional
            The zero-frequency DQE. Default 1.0.

        Returns
        -------
        DetectorResponse
        """
        f = torch.as_tensor(frequencies, dtype=torch.float64).cpu().numpy()
        values = torch.as_tensor(mtf, dtype=torch.float64).cpu().numpy()
        if f.ndim != 1 or f.shape != values.shape or len(f) < 2:
            raise ValueError(
                "frequencies and mtf must be 1D, of equal length and at least 2 "
                f"entries, got shapes {f.shape} and {values.shape}"
            )
        if not (np.diff(f) > 0).all():
            raise ValueError("frequencies must be increasing")

        def curve(k: torch.Tensor) -> torch.Tensor:
            read = np.interp(k.detach().cpu().numpy(), f, values)
            return torch.as_tensor(read, dtype=k.dtype, device=k.device)

        return cls(curve, dqe0)

    def on_grid(
        self,
        n: int,
        pixel_size: float,
        physical_pixel_size: float | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor | None:
        """
        The MTF on an image's Fourier grid, as :func:`detector_mtf` returns it.

        Parameters
        ----------
        n : int
            Image size in pixels along each axis.
        pixel_size : float
            Pixel size of the image in Angstrom.
        physical_pixel_size : float, optional
            Pixel size at which the movies were recorded, in Angstrom.
            Default None, the image pixel.
        device : str or torch.device, optional
            Default 'cpu'.

        Returns
        -------
        torch.Tensor or None
            ``(n, n)`` in unshifted FFT order, or None without an MTF.
        """
        if self.mtf is None:
            return None
        k = torch.fft.fftfreq(n, pixel_size, device=device)
        k_rad = torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
        return self._evaluate(k_rad * (physical_pixel_size or pixel_size))

    def _evaluate(self, f: torch.Tensor) -> torch.Tensor:
        """``mtf(f)``, checked to be a tensor of the same shape."""
        assert self.mtf is not None
        out = self.mtf(f)
        if not isinstance(out, torch.Tensor) or out.shape != f.shape:
            got = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out)
            raise ValueError(
                f"the MTF must return a tensor of its input's shape {tuple(f.shape)}, "
                f"got {got}"
            )
        return out.to(f)
