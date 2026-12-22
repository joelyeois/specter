"""
Per-group astigmatism refined against a fixed map, by Newton's method.

A micrograph has two unknowns (`Reconstructor`'s ``astigmatism_offset``) and
tens of particles, and no two micrographs share a parameter, so the Hessian is
one 2 x 2 block per micrograph. Automatic differentiation through the transfer
function gives every block in one pass over the particles, and Newton steps on
them converge in a few passes with no learning rate to choose.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ._reconstructor import Reconstructor

#: Longest step one pass may take in either component, in Angstrom. The
#: objective is quadratic near its minimum and not beyond.
MAX_STEP = 60.0
#: Particles the noise power is measured on.
_NOISE_PARTICLES = 6000


@dataclass
class NewtonPass:
    """
    What one pass over the particles measured, and the step it took.

    Attributes
    ----------
    objective : float
        Negative log posterior before the step, in nats, up to a constant.
    rms_step, max_step : float
        The step's root mean square and largest component, in Angstrom.
    """

    objective: float
    rms_step: float
    max_step: float


class AstigmatismRefiner:
    """
    Newton refinement of a `Reconstructor`'s per-group astigmatism, map held fixed.

    The objective is the particles' negative log-likelihood under Gaussian
    noise of the measured power, over ``min_resolution`` to
    ``max_resolution``, plus a zero-mean Gaussian prior on each correction.

    Parameters
    ----------
    model : Reconstructor
        Built with ``ctf_groups`` and ``lr_A`` set, so that its
        ``astigmatism_offset`` is a parameter. Its map, poses and every other
        transfer-function term are held fixed.
    images : torch.Tensor
        The particles in counts, shape (N, H, W), in the model's order. May
        stay on the host.
    max_resolution : float
        Finest resolution fitted, in Angstrom.
    min_resolution : float, optional
        Coarsest resolution fitted, in Angstrom. Default 20.
    batchsize : int, optional
        Particles per forward and backward pass. Default 96 at a box of 300,
        scaled by the image area, which takes about 6 GiB.
    """

    def __init__(
        self,
        model: Reconstructor,
        images: torch.Tensor,
        max_resolution: float,
        min_resolution: float = 20.0,
        batchsize: int | None = None,
    ) -> None:
        offset = model.astigmatism_offset
        if not isinstance(offset, torch.nn.Parameter) or model.ctf_groups is None:
            raise ValueError("the model needs ctf_groups and lr_A set.")
        if not 0 < max_resolution < min_resolution:
            raise ValueError(
                f"max_resolution={max_resolution} must be positive and finer than "
                f"min_resolution={min_resolution}."
            )
        self.model: Reconstructor = model.eval()
        self.images: torch.Tensor = images
        self.offset: torch.nn.Parameter = offset
        height, width = images.shape[-2:]
        if batchsize is None:
            batchsize = max(1, int(96 * 300**2 / (height * width)))
        self.batchsize: int = batchsize
        device = offset.device
        fy = torch.fft.fftfreq(height, d=model.voxel_size, device=device)
        fx = torch.fft.fftfreq(width, d=model.voxel_size, device=device)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None] ** 2)
        self._ring: torch.Tensor = torch.round(k * width * model.voxel_size).long()
        self._band: torch.Tensor = (k >= 1 / min_resolution) & (k <= 1 / max_resolution)
        if not bool(self._band.any()):
            raise ValueError("no Fourier coefficient lies in the fitted band.")
        # Batches of whole micrographs, near enough: a group split between two
        # batches contributes to its block from both.
        self._order: torch.Tensor = torch.argsort(model.ctf_groups, stable=True)
        self._weight: torch.Tensor = self._noise_weight()

    def _residual(self, idx: torch.Tensor) -> torch.Tensor:
        """The Fourier transform of image minus prediction, for one batch."""
        model = self.model
        with torch.no_grad():
            waves = model.exit_waves(idx)
        out = model.images_from_waves(waves, idx).float()
        level = model.dose * model.voxel_size**2
        scale = model.scale[idx][:, None, None]
        images = self.images[idx.to(self.images.device)].to(out.device).float()
        return torch.fft.fft2(images - (level + scale * (out - level)))

    @torch.no_grad()
    def _noise_weight(self) -> torch.Tensor:
        """``1 / (2 P)`` per coefficient in the band, P its ring's residual power."""
        n = len(self.images)
        generator = torch.Generator().manual_seed(0)
        chosen = torch.randperm(n, generator=generator)[:_NOISE_PARTICLES]
        rings = int(self._ring.max()) + 1
        power = torch.zeros(rings, dtype=torch.float64, device=self.offset.device)
        for idx in chosen.to(self.offset.device).split(self.batchsize):
            square = self._residual(idx).abs().double().square().sum(0)
            power.index_add_(0, self._ring.flatten(), square.flatten())
        count = torch.bincount(self._ring.flatten(), minlength=rings) * len(chosen)
        mean = (power / count.clamp(min=1)).float()[self._ring]
        # A coefficient and its Friedel mate are one measurement: hence 1 / 2.
        return torch.where(self._band, 0.5 / mean, torch.zeros_like(mean))

    def _derivatives(self) -> tuple[float, torch.Tensor, torch.Tensor]:
        """The likelihood term, its gradient (G, 2) and Hessian blocks (G, 2, 2)."""
        offset = self.offset
        gradient = torch.zeros_like(offset, dtype=torch.float64)
        hessian = gradient.new_zeros((len(offset), 2, 2))
        total = 0.0
        for idx in self._order.split(self.batchsize):
            residual = self._residual(idx)
            loss = (
                (residual.real.square() + residual.imag.square()) * self._weight
            ).sum()
            (g,) = torch.autograd.grad(loss, offset, create_graph=True)
            # Groups do not couple, so the gradient of a component summed over
            # groups is that component's row of every group's block.
            for c in range(2):
                (row,) = torch.autograd.grad(g[:, c].sum(), offset, retain_graph=c == 0)
                hessian[:, c] += row.double()
            gradient += g.detach().double()
            total += float(loss.detach())
        return total, gradient, 0.5 * (hessian + hessian.transpose(1, 2))

    def step(self, tau: tuple[float, float] | None = None) -> NewtonPass:
        """
        One pass over the particles and one Newton step on every group.

        Parameters
        ----------
        tau : tuple of float, optional
            Standard deviation of the Gaussian prior on each component, in
            Angstrom. None is no prior: maximum likelihood.

        Returns
        -------
        NewtonPass
        """
        objective, gradient, hessian = self._derivatives()
        current = self.offset.detach().double()
        if tau is not None:
            precision = current.new_tensor(tau) ** -2
            gradient = gradient + current * precision
            hessian = hessian + torch.diag(precision)
            prior = 0.5 * current.square() * precision
            objective = objective + float(prior.sum())
        # Move along each block's eigenvectors by |curvature|, so that a group
        # away from its minimum, where the curvature can be negative, still
        # descends.
        curvature, axes = torch.linalg.eigh(hessian)
        curvature = curvature.abs()
        floor = 1e-6 * curvature.max(1, keepdim=True).values
        curvature = curvature.maximum(floor).clamp(min=1e-12)
        along = (axes.transpose(1, 2) @ gradient[..., None])[..., 0] / curvature
        step = -(axes @ along[..., None])[..., 0]
        longest = step.abs().max(1, keepdim=True).values.clamp(min=1e-12)
        step = step * (MAX_STEP / longest).clamp(max=1.0)
        with torch.no_grad():
            self.offset.add_(step.to(self.offset.dtype))
        return NewtonPass(
            objective, float(step.square().mean().sqrt()), float(step.abs().max())
        )


def prior_width(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    The real spread of the corrections, from two independent estimates of them.

    Each half's estimate is the correction plus noise of its own particles,
    and the two noises are independent, so the covariance between the halves
    is the variance of the correction alone.

    Parameters
    ----------
    a, b : torch.Tensor
        The two halves' corrections of the same groups, shape (G, 2), in
        Angstrom, refined without a prior.

    Returns
    -------
    tau : tuple of float
        Standard deviation per component, in Angstrom; 0 where the halves do
        not agree.
    correlation : tuple of float
        Between the halves, per component.
    """
    a, b = a.double() - a.double().mean(0), b.double() - b.double().mean(0)
    covariance = (a * b).mean(0)
    spread = torch.sqrt(a.square().mean(0) * b.square().mean(0)).clamp(min=1e-12)
    tau = covariance.clamp(min=0).sqrt()
    r = covariance / spread
    return (float(tau[0]), float(tau[1])), (float(r[0]), float(r[1]))
