"""
Astigmatism per micrograph and higher-order aberrations per exposure group, together.

The two overlap: the first two of CryoSPARC's four tetrafoil values are secondary
astigmatism, with the angular dependence of astigmatism, so whichever is refined alone takes up part of the other's error.
One Gauss-Newton step therefore solves for both. A micrograph lies in one
exposure group, which makes the normal equations bordered: each micrograph's
two unknowns couple only to its group's ten, and are eliminated in closed form.

Every unknown is expressed as the phase it gives at the finest fitted
resolution, in radians, so one tolerance and one step limit serve them all.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection
from dataclasses import dataclass

import torch

from ..constants import energy_to_wavelength
from ..imaging import ExitWave
from ._ctf_refinement import AstigmatismRefiner, Refinement
from ._reconstructor import Reconstructor

#: The unknowns of an exposure group, in order.
ABERRATIONS = (
    "beam tilt x",
    "beam tilt y",
    "trefoil 1",
    "trefoil 2",
    "tetrafoil 1",
    "tetrafoil 2",
    "tetrafoil 3",
    "tetrafoil 4",
    "image shift x",
    "image shift y",
)
#: The terms that can be refined or held, and their places in `ABERRATIONS`. An
#: image shift partly has the effect of beam tilt, so the two go together.
TERMS = {
    "beam_tilt": (0, 1, 8, 9),
    "trefoil": (2, 3),
    "tetrafoil": (4, 5, 6, 7),
}
#: Longest step of one iteration in any unknown, in radians.
_MAX_STEP = 4.0
#: Width, in radians, of the prior that only keeps a group of few particles in
#: the range where its images respond linearly.
_LOOSE = 10.0
#: One particle of a micrograph in this many is differentiated for the
#: Gauss-Newton matrix, which is scaled up to all of them. The matrix only sets
#: how far a step goes; where the steps end is set by the gradient, which takes
#: every particle.
_CURVATURE_STRIDE = 4
#: Steps after which a block still moving has its matrix formed again, now from
#: every particle. Few need it: groups of few particles, or far from the start.
_RENEW_AFTER = 4
#: Particles the starting values shared by all groups are fitted to.
_SHARED_PARTICLES = 3000
#: Resolutions, in Angstrom, at which the shared fit's band opens. From about
#: 60 rad off, a fit to the full band at once stops at a wrong minimum.
_BANDS = (8.0, 5.0, 3.3, 2.4)
#: Phase given to a term that starts at exactly zero, in radians. The transfer
#: function leaves such a term out, and with it the term's derivative.
_NUDGE = 1e-4


@dataclass
class GroupPrior:
    """
    Gaussian prior on the groups' values of some terms, in radians.

    Attributes
    ----------
    mean : torch.Tensor
        Shape (Q,), on the total value rather than the correction.
    covariance : torch.Tensor
        Shape (Q, Q).
    """

    mean: torch.Tensor
    covariance: torch.Tensor


@dataclass
class Estimates:
    """
    What the data alone give for every group, in radians, with noise variances.

    Total values rather than corrections, so that two halves can be compared
    whatever values each started from.

    Attributes
    ----------
    astigmatism, astigmatism_variance : torch.Tensor
        Shape (M, 2), as `JointCTFRefiner.astigmatism_values`.
    aberrations, aberrations_variance : torch.Tensor
        Shape (E, 10), as `JointCTFRefiner.values`.
    """

    astigmatism: torch.Tensor
    astigmatism_variance: torch.Tensor
    aberrations: torch.Tensor
    aberrations_variance: torch.Tensor


class JointCTFRefiner(AstigmatismRefiner):
    """
    Gauss-Newton refinement of astigmatism and higher-order aberrations, map held fixed.

    Parameters
    ----------
    model : Reconstructor
        Built with ``ctf_groups``, each inside one of `exposure_groups`.
    images : torch.Tensor
        The particles in counts, shape (N, H, W), in the model's order.
    exposure_groups : torch.Tensor
        What shares one set of aberrations: ``0 .. E-1`` per particle.
    max_resolution, min_resolution : float
        The fitted band, in Angstrom.
    astigmatism : bool, optional
        Refine the micrographs' astigmatism as well. Default True.
    terms : collection of str, optional
        Which of `TERMS` to refine; the others keep their recorded values.
        Default all.
    image_shift : torch.Tensor, optional
        Each particle's recorded image shift in Angstrom, shape (N, 2), already
        part of the model's translations. Default zero.
    batchsize : int, optional
        Particles per run of the model.
    """

    def __init__(
        self,
        model: Reconstructor,
        images: torch.Tensor,
        exposure_groups: torch.Tensor,
        max_resolution: float,
        min_resolution: float = 20.0,
        astigmatism: bool = True,
        terms: Collection[str] = tuple(TERMS),
        image_shift: torch.Tensor | None = None,
        batchsize: int | None = None,
    ) -> None:
        assert model.ctf_groups is not None
        self.micrographs: torch.Tensor = model.ctf_groups
        pairs = torch.unique(
            torch.stack([self.micrographs, exposure_groups.to(self.micrographs)]), dim=1
        )
        if len(torch.unique(pairs[0])) != pairs.shape[1]:
            raise ValueError("every micrograph must lie in one exposure group.")
        model.register_aberrations(exposure_groups)
        super().__init__(model, images, max_resolution, min_resolution, batchsize)
        assert model.aberration_groups is not None
        assert model.aberration_offset is not None
        self.astigmatism: bool = astigmatism
        self.max_resolution: float = max_resolution
        #: Places in `ABERRATIONS` of the terms refined.
        self.free: list[int] = sorted(i for term in terms for i in TERMS[term])
        if not self.free:
            raise ValueError(f"terms must name at least one of {sorted(TERMS)}.")
        self.groups = model.aberration_groups
        self._blocks = self._make_blocks()
        self.aberrations: torch.Tensor = model.aberration_offset
        self.shift: torch.Tensor = self.aberrations.new_zeros(len(self.aberrations), 2)
        self.exposure_of: torch.Tensor = pairs[1][torch.argsort(pairs[0])]
        device = self.offset.device
        k, wavelength = 1 / max_resolution, float(energy_to_wavelength(model.voltage))
        #: Native units per radian: Angstrom, rad A^3, rad A^4, Angstrom.
        self.unit: torch.Tensor = torch.tensor(
            [1 / (math.pi * wavelength * k**2)] * 2
            + [k**-3] * 4
            + [k**-4] * 4
            + [1 / (2 * math.pi * k)] * 2,
            device=device,
        )
        height, width = images.shape[-2:]
        self._fy: torch.Tensor = torch.fft.fftfreq(
            height, model.voxel_size, device=device
        )
        self._fx: torch.Tensor = torch.fft.fftfreq(
            width, model.voxel_size, device=device
        )
        self.recorded: torch.Tensor = self._recorded(image_shift)
        #: Every micrograph's last Gauss-Newton matrix, from the data alone.
        self._matrices: torch.Tensor = torch.zeros(
            len(self.offset), 12, 12, dtype=torch.float64
        )
        #: Every unknown is differentiated at once, in three times the memory.
        self._matrix_batch: int = max(1, self.batchsize // 3)
        self._sampled, self._stands_for = self._curvature_sample()
        self.recorded_astigmatism, self._axes = self._recorded_astigmatism()
        self._nudge()

    def _nudge(self) -> None:
        """Move terms that are exactly zero, which would have no derivative."""
        dead = self.values()[:, :8].abs().amax(0) < 1e-9
        dead &= torch.isin(torch.arange(8), torch.tensor(self.free)).to(dead)
        self.aberrations[:, dead] += _NUDGE * self.unit[2:10][dead]

    def forget_recorded(self) -> None:
        """Start the refined terms from zero instead of their recorded values."""
        native = torch.zeros_like(self.recorded)
        native[:, self.free] = -self.recorded[:, self.free]
        native *= self.unit[2:]
        self.aberrations.copy_(native[:, :8].to(self.aberrations))
        self.shift.copy_(native[:, 8:].to(self.shift))
        self._nudge()

    def _recorded_astigmatism(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Every micrograph's astigmatism as recorded, and the frame of its correction.

        The first is the vector of length ``(dfu - dfv) / 2`` at twice the angle,
        in radians, shape (M, 2). A correction is measured along the recorded
        axis and at 45 degrees to it, a frame of the micrograph's own; the
        second turns it into that vector's, shape (M, 2, 2).
        """
        model = self.model
        half = (0.5 * (model.dfu - model.dfv)).double()
        turn = 2 * torch.deg2rad(model.dfang.double())
        vector = torch.stack([half * torch.cos(turn), half * torch.sin(turn)], 1)
        total = vector.new_zeros(len(self.offset), 2)
        total.index_add_(0, self.micrographs, vector)
        count = torch.bincount(self.micrographs, minlength=len(total)).clamp(min=1)
        mean = total / count[:, None]
        angle = torch.atan2(mean[:, 1], mean[:, 0])
        cos, sin = torch.cos(angle), torch.sin(angle)
        axes = torch.stack([torch.stack([cos, -sin], 1), torch.stack([sin, cos], 1)], 1)
        return mean / self.unit[:2], axes

    def astigmatism_values(self) -> torch.Tensor:
        """Every micrograph's astigmatism vector, in radians, shape (M, 2)."""
        own = self.offset.double() / self.unit[:2]
        return self.recorded_astigmatism + (self._axes @ own[..., None])[..., 0]

    def _recorded(self, image_shift: torch.Tensor | None) -> torch.Tensor:
        """Each group's aberrations as the model was given them, radians, (E, 10)."""
        model = self.model
        wavelength = float(energy_to_wavelength(model.voltage))
        coma = 2 * math.pi * wavelength**2 * model.cs
        names = ["trefoil1", "trefoil2", *(f"tetrafoil{i}" for i in range(1, 5))]
        values = torch.stack(
            [torch.sin(model.tiltx) * coma, torch.sin(model.tilty) * coma]
            + [getattr(model, name) for name in names],
            1,
        ).double()
        if image_shift is None:
            image_shift = values.new_zeros(len(values), 2)
        values = torch.cat([values, image_shift.to(values)], 1)
        total = values.new_zeros(len(self.aberrations), 10)
        total.index_add_(0, self.groups, values)
        count = torch.bincount(self.groups, minlength=len(total)).clamp(min=1)
        return total / count[:, None] / self.unit[2:]

    def values(self) -> torch.Tensor:
        """Every group's aberrations, in radians at the finest resolution, (E, 10)."""
        own = torch.cat([self.aberrations, self.shift], 1).double()
        return self.recorded + own / self.unit[2:]

    def _predict(
        self, waves: ExitWave, idx: torch.Tensor, change: torch.Tensor
    ) -> torch.Tensor:
        """
        The scaled images' Fourier transform, background removed.

        `change`, in radians, is added to the particles' corrections: shape
        (12,) for all alike or (B, 12) for each its own.
        """
        model, native = self.model, (change * self.unit).expand(len(idx), 12)
        place = torch.zeros_like(self.groups)
        place[idx] = torch.arange(len(idx), device=place.device)
        kept = model.ctf_groups, model.aberration_groups
        try:
            model.ctf_groups = model.aberration_groups = place
            model.astigmatism_offset = (
                self.offset[self.micrographs[idx]] + native[:, :2]
            )
            model.aberration_offset = (
                self.aberrations[self.groups[idx]] + native[:, 2:10]
            )
            images = model.images_from_waves(waves, idx).float()
        finally:
            model.ctf_groups, model.aberration_groups = kept
            model.astigmatism_offset = self.offset
            model.aberration_offset = self.aberrations
        level = model.dose * model.voxel_size**2
        scaled = torch.fft.fft2((images - level) * model.scale[idx][:, None, None])
        shift = (self.shift[self.groups[idx]] + native[:, 10:])[..., None, None]
        turn = shift[:, 0] * self._fx + shift[:, 1] * self._fy[:, None]
        return scaled * torch.exp(-2j * math.pi * turn)

    def _data(self, idx: torch.Tensor) -> torch.Tensor:
        """The images' Fourier transform, background removed."""
        level = self.model.dose * self.model.voxel_size**2
        images = self.images[idx.to(self.images.device)].to(self.offset.device)
        return torch.fft.fft2(images.float() - level)

    def _whiten(self, transform: torch.Tensor) -> torch.Tensor:
        """The band's coefficients over their noise, as real numbers, (..., P)."""
        inside = self._weight > 0
        weighted = transform[..., inside] * self._weight[inside].sqrt()
        return torch.view_as_real(weighted).flatten(-2)

    def _responses_to_all(self, waves: ExitWave, idx: torch.Tensor) -> torch.Tensor:
        """Each particle's whitened response to its refined unknowns, (B, F, P)."""
        at = self.unit.new_zeros(12)

        def respond(tangent: torch.Tensor) -> torch.Tensor:
            def predict(change: torch.Tensor) -> torch.Tensor:
                return self._whiten(self._predict(waves, idx, change))

            return torch.func.jvp(predict, (at,), (tangent,))[1]

        units = torch.eye(12, device=at.device)[self._unknowns()]
        return torch.func.vmap(respond)(units).transpose(0, 1)

    def _unknowns(self) -> list[int]:
        """Places among the 12 unknowns of those refined."""
        return [0, 1] * self.astigmatism + [2 + i for i in self.free]

    def _curvature_sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The particles the matrix is formed from, and what each stands for.

        Every `_CURVATURE_STRIDE`-th particle of each micrograph, the first
        always. The second is the number of its micrograph's particles for each
        one taken, shape (M,).
        """
        order = torch.argsort(self.micrographs, stable=True)
        sizes = torch.bincount(self.micrographs, minlength=len(self.offset))
        first = sizes.cumsum(0) - sizes
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=order.device)
        rank -= first[self.micrographs]
        taken = -(-sizes // _CURVATURE_STRIDE)
        return rank % _CURVATURE_STRIDE == 0, sizes / taken.clamp(min=1)

    def _matrix(self, idx: torch.Tensor, sampled: bool = True) -> torch.Tensor:
        """
        The Gauss-Newton matrix of particles `idx`, shape (B, 12, 12).

        Zero for a particle that is not in the sample, and scaled up for one
        that is, so that sums over a micrograph stand for all of it. Without
        `sampled`, every particle is computed.
        """
        out = self.unit.new_zeros((len(idx), 12, 12), dtype=torch.float64)
        inside = self._sampled[idx] | (not sampled)
        chosen = idx[inside]
        if len(chosen) > 0:
            stands_for = self._stands_for[self.micrographs[chosen]].double()
            if not sampled:
                stands_for = torch.ones_like(stands_for)
            matrix = torch.cat(
                [
                    self._equations(self.model.exit_waves(part), part)[2]
                    for part in chosen.split(self._matrix_batch)
                ]
            )
            out[inside] = matrix * stands_for[:, None, None]
        return out

    def _equations(
        self, waves: ExitWave, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Each particle's misfit (B,), gradient (B, 12) and matrix (B, 12, 12).

        Rows and columns of the unknowns held fixed are zero.
        """
        responses = self._responses_to_all(waves, idx)
        place = torch.tensor(self._unknowns(), device=responses.device)
        zero = self.unit.new_zeros(12)
        residual = self._whiten(self._data(idx) - self._predict(waves, idx, zero))
        gradient = responses.new_zeros((len(idx), 12), dtype=torch.float64)
        matrix = responses.new_zeros((len(idx), 12, 12), dtype=torch.float64)
        gradient[:, place] = (
            -2 * torch.einsum("bqp,bp->bq", responses, residual).double()
        )
        matrix[:, place[:, None], place] = 2 * (responses @ responses.mT).double()
        return residual.double().square().sum(-1), gradient, matrix

    def _gradient(self, waves: ExitWave, idx: torch.Tensor) -> torch.Tensor:
        """Each particle's gradient alone, by backpropagation, (B, 12)."""
        with torch.enable_grad():
            change = self.unit.new_zeros(len(idx), 12).requires_grad_(True)
            residual = self._whiten(self._data(idx) - self._predict(waves, idx, change))
            (gradient,) = torch.autograd.grad(residual.square().sum(), change)
        return gradient.double()

    @torch.no_grad()
    def misfit(
        self, idx: torch.Tensor, change: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Each particle's negative log-likelihood, up to a constant, shape (B,)."""
        at = self.unit.new_zeros(12) if change is None else change
        parts = []
        for batch in idx.split(self.batchsize):
            waves = self.model.exit_waves(batch)
            residual = self._data(batch) - self._predict(waves, batch, at)
            square = residual.abs().double().square() * self._weight
            parts.append(square.sum((-2, -1)))
        return torch.cat(parts)

    @torch.no_grad()
    def gain(
        self,
        astigmatism: torch.Tensor,
        values: torch.Tensor,
        known: torch.Tensor,
        particles: int = 20000,
    ) -> torch.Tensor:
        """
        How much better other values explain these particles than the recorded ones.

        Given the other half's values, this is a test on particles that
        had no part in them: noise that was fitted lowers it.

        Parameters
        ----------
        astigmatism : torch.Tensor
            For this model's micrographs, in radians, as `astigmatism_values`.
        values : torch.Tensor
            Aberrations of its exposure groups, in radians, as `values` gives.
        known : torch.Tensor
            Which particles have both, shape (N,).
        particles : int, optional
            Most particles compared, chosen at random. Default 20000.

        Returns
        -------
        torch.Tensor
            The gain in log-likelihood of each particle compared.
        """
        chosen = torch.nonzero(known)[:, 0]
        order = torch.randperm(len(chosen), generator=torch.Generator().manual_seed(2))
        idx = chosen[order[:particles].to(chosen.device)].sort().values
        kept = self.offset.clone(), self.aberrations.clone(), self.shift.clone()
        native = torch.zeros_like(self.recorded)
        native[:, self.free] = (values.to(self.recorded) - self.recorded)[:, self.free]
        native *= self.unit[2:]
        change = astigmatism.to(self.recorded) - self.recorded_astigmatism
        turned = (self._axes.mT @ change[..., None])[..., 0]
        try:
            if self.astigmatism:
                self.offset.copy_((turned * self.unit[:2]).to(self.offset))
            else:
                self.offset.zero_()
            self.aberrations.copy_(native[:, :8].to(self.aberrations))
            self.shift.copy_(native[:, 8:].to(self.shift))
            corrected = self.misfit(idx)
            for buffer in (self.offset, self.aberrations, self.shift):
                buffer.zero_()
            return self.misfit(idx) - corrected
        finally:
            for buffer, value in zip(
                (self.offset, self.aberrations, self.shift), kept, strict=True
            ):
                buffer.copy_(value)

    @torch.no_grad()
    def _measure_noise(self, finest: float) -> None:
        """Weights from the current corrections' residual, over a band to `finest`."""
        n, rings = len(self.images), int(self._ring.max()) + 1
        chosen = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:2000]
        power = torch.zeros(rings, dtype=torch.float64, device=self.offset.device)
        zero = self.unit.new_zeros(12)
        for idx in chosen.to(self.offset.device).split(self.batchsize):
            waves = self.model.exit_waves(idx)
            square = (self._data(idx) - self._predict(waves, idx, zero)).abs().double()
            power.index_add_(0, self._ring.flatten(), square.square().sum(0).flatten())
        count = torch.bincount(self._ring.flatten(), minlength=rings) * len(chosen)
        mean = (power / count.clamp(min=1)).float()[self._ring]
        k = torch.hypot(self._fy[:, None], self._fx[None])
        band = self._band & (k <= 1 / finest)
        self._weight = torch.where(band, 0.5 / mean, torch.zeros_like(mean))

    @torch.no_grad()
    def refine_shared(
        self, report: Callable[[float, torch.Tensor], None] | None = None
    ) -> None:
        """
        One correction for all groups, the band opened from coarse to fine.

        For values far from the truth, such as aberrations never measured.
        Damped Gauss-Newton on a random subset; astigmatism is left alone.

        Parameters
        ----------
        report : callable, optional
            Called after each band with its resolution and the correction.
        """
        n = len(self.images)
        chosen = torch.randperm(n, generator=torch.Generator().manual_seed(1))
        idx = chosen[:_SHARED_PARTICLES].sort().values.to(self.offset.device)
        bands = [b for b in _BANDS if b > 1.1 * self.max_resolution]
        for band in (*bands, self.max_resolution):
            self._measure_noise(band)
            # The next band moves the answer by more than a coarse one resolves.
            self._descend(idx, 0.05 if band > self.max_resolution else 0.01)
            if report is not None:
                report(band, self.values().mean(0))
        self._measure_noise(self.max_resolution)

    def _descend(self, idx: torch.Tensor, tolerance: float) -> None:
        """Damped Gauss-Newton steps in one correction shared by every group."""
        damping = 1e-3
        free = torch.tensor(self.free, device=self.unit.device) + 2
        misfit, gradient, matrix = self._sum_equations(idx)
        for _ in range(12):
            damped = matrix + damping * torch.diag(matrix.diagonal())
            step = torch.zeros_like(gradient)
            step[free] = -torch.linalg.solve(
                damped[free[:, None], free], gradient[free]
            )
            if float(self.misfit(idx, step.float()).sum()) < misfit:
                self._move(torch.zeros_like(self.offset), step[2:])
                damping = max(damping / 5, 1e-6)
                if float(step.abs().max()) < tolerance:
                    return
                if float(step.abs().max()) > 0.5:
                    misfit, gradient, matrix = self._sum_equations(idx)
                else:  # the matrix has hardly changed
                    misfit, gradient, _ = self._sum_equations(idx, with_matrix=False)
            else:
                damping *= 10
                if damping > 1e4:
                    return

    def _sum_equations(
        self, idx: torch.Tensor, with_matrix: bool = True
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        """The misfit, gradient and matrix of `idx`, the last from a sample of them."""
        misfit = float(self.misfit(idx).sum())
        gradient = self.unit.new_zeros(12, dtype=torch.float64)
        matrix = self.unit.new_zeros((12, 12), dtype=torch.float64)
        for batch in idx.split(self.batchsize):
            gradient += self._gradient(self.model.exit_waves(batch), batch).sum(0)
        if with_matrix:
            sample = idx[::_CURVATURE_STRIDE]
            for batch in sample.split(self._matrix_batch):
                matrix += self._equations(self.model.exit_waves(batch), batch)[2].sum(0)
            matrix *= len(idx) / len(sample)
        return misfit, gradient, matrix

    def _move(
        self,
        astigmatism: torch.Tensor,
        aberrations: torch.Tensor,
        micrographs: torch.Tensor | slice = slice(None),
        groups: torch.Tensor | slice = slice(None),
    ) -> None:
        """Add steps, in radians, to the corrections."""
        native = aberrations * self.unit[2:]
        self.offset[micrographs] += (astigmatism * self.unit[:2]).to(self.offset)
        self.aberrations[groups] += native[..., :8].to(self.aberrations)
        self.shift[groups] += native[..., 8:].to(self.shift)

    @torch.no_grad()
    def refine_groups(
        self,
        astigmatism_prior: GroupPrior | None = None,
        prior: GroupPrior | None = None,
        max_iterations: int = 16,
        tolerance: float = 0.01,
        fresh: int = 1,
        report: Callable[[float], None] | None = None,
    ) -> tuple[Refinement, Estimates]:
        """
        Step every micrograph and exposure group together until the steps are short.

        Parameters
        ----------
        astigmatism_prior : GroupPrior, optional
            On each micrograph's astigmatism. None leaves it to the data.
        prior : GroupPrior, optional
            On each group's refined aberrations, in the order of `ABERRATIONS`.
            None leaves them to the data.
        max_iterations : int, optional
            Most steps a group takes. Default 16.
        tolerance : float, optional
            Root-mean-square step, in radians, that ends a block's iterations.
        fresh : int, optional
            Steps that compute the Gauss-Newton matrix anew. Later ones keep
            it and compute the gradient alone, which is exact, so they reach the
            same minimum. Default 1; 0 keeps an earlier run's.
        report : callable, optional
            Called with the fraction of the particles done after each block.

        Returns
        -------
        refinement : Refinement
            ``rms_step`` in radians.
        estimates : Estimates
        """
        device = self.offset.device
        free = torch.tensor(self.free, device=device)
        eye = torch.eye(max(len(free), 2), dtype=torch.float64, device=device)
        fine, center = eye[:2, :2] / _LOOSE**2, None
        if astigmatism_prior is not None:
            fine = torch.linalg.inv(astigmatism_prior.covariance.to(eye))
            center = astigmatism_prior.mean.to(eye)
        coarse, mean = eye / _LOOSE**2, None
        if prior is not None:
            coarse = torch.linalg.inv(prior.covariance.to(eye))
            mean = prior.mean.to(eye)
        estimate, estimate_a = self.recorded.clone(), self.recorded_astigmatism.clone()
        variance = torch.full_like(estimate, math.inf)
        variance_a = torch.full_like(estimate_a, math.inf)
        particles = steps = unconverged = 0
        square = 0.0
        for block in self._blocks:
            everyone = torch.cat(block)
            groups = torch.unique(self.groups[everyone])
            micrographs = torch.unique(self.micrographs[everyone])
            parent = torch.searchsorted(groups, self.exposure_of[micrographs])
            kept = self.model.exit_waves(block[0]) if len(block) == 1 else None
            start = self.values()[groups][:, free]
            start_a = self.astigmatism_values()[micrographs]
            axes = self._axes[micrographs]
            taken = 0
            data_h = self._matrices[micrographs.cpu()].to(device)
            for _ in range(max_iterations):
                taken += 1
                g = eye.new_zeros((len(micrographs), 12))
                renew = taken > 1 and (taken - 1) % _RENEW_AFTER == 0
                if taken <= fresh or renew:
                    data_h.zero_()
                for idx in block:
                    waves = kept if kept is not None else self.model.exit_waves(idx)
                    where = torch.searchsorted(micrographs, self.micrographs[idx])
                    if taken <= fresh or renew:
                        data_h.index_add_(0, where, self._matrix(idx, not renew))
                    g.index_add_(0, where, self._gradient(waves, idx))
                h = data_h.clone()
                if self.astigmatism:
                    now_a = self.astigmatism_values()[micrographs]
                    away = (now_a - (start_a if center is None else center)) @ fine
                    data_g = g[:, :2].clone()
                    g[:, :2] += (axes.mT @ away[..., None])[..., 0]
                    h[:, :2, :2] += axes.mT @ fine @ axes
                else:
                    g[:, :2] = h[:, :2] = h[:, :, :2] = 0
                    h[:, :2, :2] = eye[:2, :2]
                # Eliminate each micrograph's own two unknowns.
                gain = torch.linalg.solve(h[:, :2, :2], h[:, :2, 2:]).mT
                reduced_g = g[:, 2:] - (gain @ g[:, :2, None])[..., 0]
                reduced_h = h[:, 2:, 2:] - gain @ h[:, :2, 2:]
                reduced_g = reduced_g[:, free]
                reduced_h = reduced_h[:, free[:, None], free]
                zeros, size_f = eye.new_zeros, len(free)
                G = zeros((len(groups), size_f)).index_add_(0, parent, reduced_g)
                H = zeros((len(groups), size_f, size_f))
                H.index_add_(0, parent, reduced_h)
                now = self.values()[groups][:, free]
                about = start if mean is None else mean
                step = -torch.linalg.solve(
                    H + coarse, (G + (now - about) @ coarse)[..., None]
                )[..., 0]
                moved = step.clamp(-_MAX_STEP, _MAX_STEP)
                step = zeros((len(groups), 10))
                step[:, free] = moved
                own = -torch.linalg.solve(h[:, :2, :2], g[:, :2, None])[..., 0]
                own = own - (gain.mT @ step[parent][..., None])[..., 0]
                own = own.clamp(-_MAX_STEP, _MAX_STEP)
                floor = 1e-9 * H.diagonal(dim1=1, dim2=2).amax(1).clamp(min=1e-12)
                inverse = torch.linalg.inv(H + floor[:, None, None] * eye)
                estimate[groups[:, None], free] = now - (inverse @ G[..., None])[..., 0]
                variance[groups[:, None], free] = inverse.diagonal(dim1=1, dim2=2).abs()
                if self.astigmatism:
                    # At the aberrations just found, and without the prior.
                    alone = torch.linalg.pinv(data_h[:, :2, :2], hermitian=True)
                    cross = (data_h[:, :2, 2:] @ step[parent][..., None])[..., 0]
                    best = -(alone @ (data_g + cross)[..., None])
                    estimate_a[micrographs] = now_a + (axes @ best)[..., 0]
                    spread = axes @ alone @ axes.mT
                    variance_a[micrographs] = spread.diagonal(dim1=1, dim2=2)
                self._move(own, step, micrographs, groups)
                size = torch.cat([own.flatten(), moved.flatten()])
                if float(size.square().mean().sqrt()) < tolerance:
                    break
            self._matrices[micrographs.cpu()] = data_h.cpu()
            square += float(step.square().sum())
            unconverged += int((step.abs().amax(1) > 5 * tolerance).sum())
            particles += len(everyone)
            steps += len(everyone) * taken
            if report is not None:
                report(particles / len(self.groups))
        return (
            Refinement(
                iterations=steps / particles,
                rms_step=math.sqrt(square / (len(self.recorded) * len(free))),
                unconverged=unconverged,
            ),
            Estimates(estimate_a, variance_a, estimate, variance),
        )


def shared_prior(
    a: torch.Tensor, b: torch.Tensor, var_a: torch.Tensor, var_b: torch.Tensor
) -> tuple[GroupPrior, torch.Tensor]:
    """
    The real distribution of the groups' values, from two estimates of them.

    The noises of the two halves are independent, so the covariance between
    their estimates is that of the real values alone. The estimates must be the
    data's own, whatever values the fit started from: recorded values that were
    fitted to both halves carry the same noise into both.

    Parameters
    ----------
    a, b : torch.Tensor
        The halves' estimates for the same groups, shape (G, Q).
    var_a, var_b : torch.Tensor
        Their noise variances.

    Returns
    -------
    prior : GroupPrior
    correlation : torch.Tensor
        Between the halves, weighted alike, shape (Q,).
    """
    noise = var_a + var_b
    # Groups of fewer particles count less, but none is counted without limit.
    weight = 1 / (noise + noise.median(0).values)
    total = weight.sum(0)
    mean = (weight * (a + b)).sum(0) / (2 * total)
    da = a - (weight * a).sum(0) / total
    db = b - (weight * b).sum(0) / total
    pair = (weight[:, :, None] * weight[:, None]).sqrt()
    covariance = (pair * da[:, :, None] * db[:, None]).sum(0) / pair.sum(0)
    covariance = (covariance + covariance.mT) / 2
    values, vectors = torch.linalg.eigh(covariance)
    # A direction in which the halves do not agree gets a width of 0.001 rad.
    covariance = vectors @ torch.diag(values.clamp(min=1e-6)) @ vectors.mT
    cross = (weight * da * db).sum(0)
    spread = ((weight * da**2).sum(0) * (weight * db**2).sum(0)).sqrt()
    return GroupPrior(mean, covariance), cross / spread.clamp(min=1e-12)
