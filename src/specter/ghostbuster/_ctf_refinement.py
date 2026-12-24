"""
Per-group astigmatism refined against a fixed map, by the Gauss-Newton method.

A micrograph has two unknowns (`Reconstructor`'s ``astigmatism_offset``) and
tens of particles, and no two micrographs share a parameter. Forward-mode
automatic differentiation of the model's own images gives every pixel's
response to both unknowns, for all micrographs at once, in one run.
The least-squares step on those responses needs no second derivative and has
no learning rate, and a few of them converge.

Nothing here depends on the scattering or aberration model: the responses are
those of whatever `Reconstructor.images_from_waves` computes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..imaging import ExitWave
from ._reconstructor import Reconstructor

#: Longest step one iteration may take in either component, in Angstrom. The
#: images respond linearly near the minimum and not beyond.
MAX_STEP = 60.0
#: Particles the noise power is measured on.
_NOISE_PARTICLES = 6000


@dataclass
class Refinement:
    """
    How a run of `AstigmatismRefiner.refine` ended.

    Attributes
    ----------
    iterations : float
        Mean number of steps a particle's group took.
    rms_step : float
        Root mean square of every group's last step, in Angstrom.
    unconverged : int
        Groups whose last step was still longer than the tolerance.
    """

    iterations: float
    rms_step: float
    unconverged: int


class AstigmatismRefiner:
    """
    Gauss-Newton refinement of a `Reconstructor`'s per-group astigmatism, map held fixed.

    The objective is the particles' negative log-likelihood under Gaussian
    noise of the measured power, over ``min_resolution`` to
    ``max_resolution``, plus a zero-mean Gaussian prior on each correction.

    Parameters
    ----------
    model : Reconstructor
        Built with ``ctf_groups``; its ``astigmatism_offset`` is refined in
        place. Its map, poses and every other transfer-function term are held
        fixed.
    images : torch.Tensor
        The particles in counts, shape (N, H, W), in the model's order. May
        stay on the host.
    max_resolution : float
        Finest resolution fitted, in Angstrom.
    min_resolution : float, optional
        Coarsest resolution fitted, in Angstrom. Default 20.
    batchsize : int, optional
        Particles per run of the model. Default 96 at a box of 300, scaled by
        the image area, which takes about 6 GiB.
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
        if offset is None or model.ctf_groups is None:
            raise ValueError("the model needs ctf_groups.")
        if not 0 < max_resolution < min_resolution:
            raise ValueError(
                f"max_resolution={max_resolution} must be positive and finer than "
                f"min_resolution={min_resolution}."
            )
        self.model: Reconstructor = model.eval()
        self.images: torch.Tensor = images
        self.offset: torch.Tensor = offset
        self.groups: torch.Tensor = model.ctf_groups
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
        self._blocks: list[list[torch.Tensor]] = self._make_blocks()
        self._weight: torch.Tensor = self._noise_weight()

    def _make_blocks(self) -> list[list[torch.Tensor]]:
        """
        Particle indices, cut so that every group lies in one block.

        A block is iterated to convergence on its own. It is one batch of
        whole groups, or one group too large for a batch, in several.
        """
        order = torch.argsort(self.groups, stable=True)
        sizes = torch.unique_consecutive(self.groups[order], return_counts=True)[1]
        blocks: list[list[torch.Tensor]] = []
        start = stop = 0
        for size in sizes.tolist():
            if stop > start and stop + size - start > self.batchsize:
                blocks.append([order[start:stop]])
                start = stop
            stop += size
            if stop - start > self.batchsize:
                blocks.append(list(order[start:stop].split(self.batchsize)))
                start = stop
        if stop > start:
            blocks.append([order[start:stop]])
        return blocks

    def _residual(self, prediction: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """The Fourier transform of image minus scaled prediction, for one batch."""
        model = self.model
        level = model.dose * model.voxel_size**2
        scale = model.scale[idx][:, None, None]
        images = self.images[idx.to(self.images.device)].to(prediction.device).float()
        return torch.fft.fft2(images - (level + scale * (prediction - level)))

    @torch.no_grad()
    def _noise_weight(self) -> torch.Tensor:
        """``1 / (2 P)`` per coefficient in the band, P its ring's residual power."""
        n = len(self.images)
        generator = torch.Generator().manual_seed(0)
        chosen = torch.randperm(n, generator=generator)[:_NOISE_PARTICLES]
        rings = int(self._ring.max()) + 1
        power = torch.zeros(rings, dtype=torch.float64, device=self.offset.device)
        for idx in chosen.to(self.offset.device).split(self.batchsize):
            residual = self._residual(self.model(idx).float(), idx)
            square = residual.abs().double().square().sum(0)
            power.index_add_(0, self._ring.flatten(), square.flatten())
        count = torch.bincount(self._ring.flatten(), minlength=rings) * len(chosen)
        mean = (power / count.clamp(min=1)).float()[self._ring]
        # A coefficient and its Friedel mate are one measurement: hence 1 / 2.
        return torch.where(self._band, 0.5 / mean, torch.zeros_like(mean))

    def _responses(
        self, waves: ExitWave, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The predicted images and their derivative by each of the two components.

        Forward-mode automatic differentiation: a unit tangent in one
        component of every group's offset is carried through the model.
        Groups do not couple, so an image's tangent is its response to its
        own group's component. Both tangents share one run of the model.

        Returns
        -------
        images : torch.Tensor
            Shape (B, H, W).
        responses : torch.Tensor
            Shape (2, B, H, W), per Angstrom.
        """
        unit = torch.zeros(2, *self.offset.shape, device=self.offset.device)
        unit[0, :, 0] = unit[1, :, 1] = 1.0

        def predict(offset: torch.Tensor) -> torch.Tensor:
            self.model.astigmatism_offset = offset
            return self.model.images_from_waves(waves, idx)

        try:
            images, responses = torch.func.vmap(
                lambda tangent: torch.func.jvp(predict, (self.offset,), (tangent,)),
                out_dims=(None, 0),
            )(unit)
        finally:
            self.model.astigmatism_offset = self.offset
        return images.float(), responses.float()

    def _normal_equations(
        self, waves: ExitWave, idx: torch.Tensor, members: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The likelihood term, gradient and Gauss-Newton matrix of each of `members`.

        Parameters
        ----------
        waves : ExitWave
            The batch's exit waves.
        idx : torch.Tensor
            Its particles.
        members : torch.Tensor
            The groups in the batch's block, sorted.

        Returns
        -------
        tuple of torch.Tensor
            Shapes (M,), (M, 2) and (M, 2, 2).
        """
        prediction, responses = self._responses(waves, idx)
        residual = self._residual(prediction, idx)
        scale = self.model.scale[idx][:, None, None]
        response = torch.fft.fft2(responses * scale)

        def product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            weighted = (a.real * b.real + a.imag * b.imag) * self._weight
            return weighted.sum((-2, -1), dtype=torch.float64)

        x, y = response[0], response[1]
        gradient = -2 * torch.stack([product(x, residual), product(y, residual)], -1)
        xy = product(x, y)
        matrix = 2 * torch.stack([product(x, x), xy, xy, product(y, y)], -1)
        where = torch.searchsorted(members, self.groups[idx])
        zeros = gradient.new_zeros
        return (
            zeros(len(members)).index_add_(0, where, product(residual, residual)),
            zeros((len(members), 2)).index_add_(0, where, gradient),
            zeros((len(members), 4)).index_add_(0, where, matrix).view(-1, 2, 2),
        )

    @torch.no_grad()
    def refine(
        self,
        tau: tuple[float, float] | None = None,
        max_iterations: int = 8,
        tolerance: float = 0.1,
        report: Callable[[float], None] | None = None,
    ) -> Refinement:
        """
        Step every group until its steps are shorter than `tolerance`.

        Starts from the model's current corrections. A block's exit waves do
        not depend on them, so they are computed once and kept for its
        iterations, unless one group fills several batches.

        Parameters
        ----------
        tau : tuple of float, optional
            Standard deviation of the Gaussian prior on each component, in
            Angstrom. None is no prior: maximum likelihood.
        max_iterations : int, optional
            Most steps a group takes. Default 8.
        tolerance : float, optional
            Root-mean-square step of a block's groups, in Angstrom, that ends
            its iterations. Default 0.1.
        report : callable, optional
            Called with the fraction of the particles done after each block.

        Returns
        -------
        Refinement
        """
        precision = self.offset.new_zeros(2, dtype=torch.float64)
        if tau is not None:
            precision = precision.new_tensor(tau) ** -2
        particles = steps = 0
        last = torch.zeros_like(self.offset, dtype=torch.float64)
        for block in self._blocks:
            members = torch.unique(self.groups[torch.cat(block)])
            kept = self.model.exit_waves(block[0]) if len(block) == 1 else None
            taken = 0
            for _ in range(max_iterations):
                taken += 1
                gradient = last.new_zeros((len(members), 2))
                matrix = last.new_zeros((len(members), 2, 2))
                for idx in block:
                    waves = kept if kept is not None else self.model.exit_waves(idx)
                    _, g, m = self._normal_equations(waves, idx, members)
                    gradient += g
                    matrix += m
                gradient += self.offset[members].double() * precision
                matrix += torch.diag(precision)
                # A group whose images do not respond keeps its correction.
                floor = 1e-6 * matrix.diagonal(dim1=1, dim2=2).amax(1).clamp(min=1e-12)
                matrix += floor[:, None, None] * torch.eye(2, device=matrix.device)
                step = -torch.linalg.solve(matrix, gradient)
                longest = step.abs().amax(1, keepdim=True).clamp(min=1e-12)
                step *= (MAX_STEP / longest).clamp(max=1.0)
                self.offset[members] += step.to(self.offset.dtype)
                if float(step.square().mean().sqrt()) < tolerance:
                    break
            last[members] = step
            size = sum(len(idx) for idx in block)
            particles += size
            steps += size * taken
            if report is not None:
                report(particles / len(self.groups))
        return Refinement(
            iterations=steps / particles,
            rms_step=float(last.square().mean().sqrt()),
            unconverged=int((last.abs().amax(1) > tolerance).sum()),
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
