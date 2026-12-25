"""
Per-particle rotations and shifts refined against a fixed map, by Gauss-Newton.

A particle has five unknowns, a rotation vector applied on the left of its
quaternion and an in-plane shift, and shares none of them with another
particle, so the normal equations are one 5 x 5 block per particle. The
forward model is never back-propagated, so no graph is held.

The Jacobian of the predicted image comes from one of two methods, which
give the same poses under every scattering model. By default it is a finite
difference in each rotation component, every stencil pose of a batch in one
scatter call, and a phase ramp on the predicted image in each shift
component. ``"forward_mode"`` is automatic differentiation of the model
itself: exact, and slower.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import roma
import torch
import torch.autograd.forward_ad as forward_ad

from specter import logger
from specter.imaging import ExitWave, Poses, Specimen
from specter.imaging import _stages as stages

from ._reconstructor import Reconstructor

#: Longest step of one iteration: rotation in degrees, shift in Angstrom. The
#: objective is quadratic near its minimum and not beyond.
MAX_ROTATION_STEP = 1.0
MAX_SHIFT_STEP = 2.0
#: Iterations with the band widening from ``start_resolution``, and at the limit.
COARSE_ITERATIONS = 4
FINE_ITERATIONS = 3
#: Particles the noise power is measured on.
_NOISE_PARTICLES = 2000
#: A feature at the band limit on the particle's rim moves by this fraction of
#: its period under the finite-difference rotation; the one-sided stencil's
#: gradient is then within about 2% of a central one's.
_STENCIL_FRACTION = 1.0 / 64.0
#: Memory the default batch may take when each pose is a posed volume, and what
#: a pose takes per voxel (measured: 7.4 GiB for 224 poses of a box of 128).
_VOLUME_BUDGET = 8 * 2**30
_BYTES_PER_VOXEL = 17
#: Initial Levenberg-Marquardt damping, its growth on a rejected step and its
#: decay on an accepted one.
_DAMPING = (1e-3, 10.0, 1.0 / 3.0)


def _default_batchsize(box: int, rotate_mode: str | None) -> int:
    """Particles per scatter call, four poses each, for a cubic map of side ``box``."""
    batchsize = 32 * 432**2 / box**2
    if rotate_mode != "surface":
        # Every stencil pose is then a whole posed volume.
        batchsize = min(batchsize, _VOLUME_BUDGET / (4 * _BYTES_PER_VOXEL * box**3))
    return min(max(int(batchsize), 1), 128)


@dataclass
class PoseRefinement:
    """
    What a refinement did to every particle, on the host.

    Attributes
    ----------
    rotation : torch.Tensor
        Total correction as a rotation vector in radians, shape (N, 3). The
        refined quaternion is ``exp(rotation) * start``.
    shift : torch.Tensor
        Total correction of the in-plane shift in Angstrom, shape (N, 2).
    covariance : torch.Tensor
        Inverse of the Gauss-Newton matrix of the last iteration, shape
        (N, 5, 5), rotation first: the covariance of the correction that the
        particle's own noise allows, in radians and Angstrom.
    """

    rotation: torch.Tensor
    shift: torch.Tensor
    covariance: torch.Tensor


class PoseRefiner:
    """
    Gauss-Newton refinement of a `Reconstructor`'s rotations and translations.

    The objective is the particles' negative log-likelihood under Gaussian
    noise of the measured power, over ``min_resolution`` to
    ``max_resolution``. Each iteration solves every particle's damped normal
    equations and keeps the step only where the objective fell.

    Parameters
    ----------
    model : Reconstructor
        Its ``rotations`` and ``translations`` are refined in place. Its map
        and every transfer-function term are held fixed.
    images : torch.Tensor
        The particles in counts, shape (N, H, W), in the model's order. May
        stay on the host.
    max_resolution : float
        Finest resolution fitted, in Angstrom.
    min_resolution : float, optional
        Coarsest resolution fitted, in Angstrom. Default 20.
    radius : float, optional
        Radius of the particle in Angstrom, which sets the finite-difference
        angle. Default 0.35 of the box width.
    batchsize : int, optional
        Particles per scatter call, which poses each of them four times.
        Default 32 at a box of 432 under the surface rotation, scaled by the
        image area, which takes about 6 GiB. The other rotation modes hold a
        volume per pose, so the default there is what fits in 8 GiB, and at
        least one particle.
    jacobian : {"finite_difference", "forward_mode"}, optional
        How the images' derivatives by the five unknowns are computed.
        Default "finite_difference".
    """

    def __init__(
        self,
        model: Reconstructor,
        images: torch.Tensor,
        max_resolution: float,
        min_resolution: float = 20.0,
        radius: float | None = None,
        batchsize: int | None = None,
        jacobian: Literal["finite_difference", "forward_mode"] = "finite_difference",
    ) -> None:
        if jacobian not in ("finite_difference", "forward_mode"):
            raise ValueError(f"unknown jacobian {jacobian!r}.")
        self.jacobian: str = jacobian
        if not 0 < max_resolution < min_resolution:
            raise ValueError(
                f"max_resolution={max_resolution} must be positive and finer than "
                f"min_resolution={min_resolution}."
            )
        self.model: Reconstructor = model.eval()
        self.images: torch.Tensor = images
        self.max_resolution: float = max_resolution
        device = model.rotations.device
        self.device: torch.device = device
        height, width = images.shape[-2:]
        voxel = model.voxel_size
        if batchsize is None:
            batchsize = _default_batchsize(width, model.propagation.rotate_mode)
        self.batchsize: int = batchsize
        if radius is None:
            radius = 0.35 * width * voxel
        self._angle: float = _STENCIL_FRACTION * max_resolution / radius
        fy = torch.fft.fftfreq(height, d=voxel, device=device)
        fx = torch.fft.fftfreq(width, d=voxel, device=device)
        self._k: torch.Tensor = torch.sqrt(fy[:, None] ** 2 + fx[None] ** 2)
        self._ring: torch.Tensor = torch.round(self._k * width * voxel).long()
        band = (self._k >= 1 / min_resolution) & (self._k <= 1 / max_resolution)
        if not bool(band.any()):
            raise ValueError("no Fourier coefficient lies in the fitted band.")
        # The image is displaced by minus the shift, so its derivative in the
        # shift is its own gradient: a ramp on its transform.
        self._ramp: torch.Tensor = torch.stack(
            [
                2j * torch.pi * fx[None].expand(height, width),
                2j * torch.pi * fy[:, None].expand(height, width),
            ]
        )
        volume = model.V if model.support is None else model.V * model.support
        self._volume: torch.Tensor = volume.detach()
        self._scatter: dict[str, Any] = asdict(model.propagation)
        self._start_rotations: torch.Tensor = model.rotations.detach().clone()
        self._start_shifts: torch.Tensor = model.translations.detach().clone()
        #: One exit wave, for the grid and the reference plane all of them share.
        self._like: ExitWave = self._waves(model.rotations[:1], model.translations[:1])
        self._weight: torch.Tensor = self._noise_weight(band)

    @torch.no_grad()
    def _waves(self, quaternions: torch.Tensor, shifts: torch.Tensor) -> ExitWave:
        """The map's exit waves at the given poses."""
        poses = Poses(quaternions, shifts, torch.arange(len(quaternions)))
        return Specimen(self._volume, self.model.voxel_size).scatter(
            poses, voltage=self.model.voltage, **self._scatter
        )

    @torch.no_grad()
    def _transfer(self, idx: torch.Tensor) -> torch.Tensor | None:
        """
        Each particle's transfer function on the image grid, shape (B, Y, X).

        A particle keeps it through every stencil pose and iteration, and
        evaluating it costs about as much as scattering. It is read off the
        forward model as the transform of its response to a point, so no
        aberration, phase plate or backend is treated separately here. None
        for the linear model, whose stage returns a contrast and not a wave.
        """
        like = self._like
        if like.linear:
            return None
        n = like.pad_nxy * like.oversample
        point = like.array.new_zeros(len(idx), n, n)
        point[:, 0, 0] = 1
        probe = replace(like, array=point, ids=torch.arange(len(idx)))
        return torch.fft.fft2(self.model.aberrate_waves(probe, idx).array)

    @torch.no_grad()
    def _images(
        self, waves: ExitWave, idx: torch.Tensor, transfer: torch.Tensor | None
    ) -> torch.Tensor:
        """Images of ``waves``, whole sets of particles ``idx``, in the data's units."""
        model = self.model
        repeats = len(waves.ids) // len(idx)
        every = idx.repeat(repeats)
        if transfer is None:
            waves = model.aberrate_waves(waves, every)
        else:

            def apply(wave: torch.Tensor, _: dict[str, torch.Tensor]) -> torch.Tensor:
                spectrum = torch.fft.fft2(wave).unflatten(0, (repeats, len(idx)))
                return torch.fft.ifft2((spectrum * transfer).flatten(0, 1))

            array = stages.aberrate(
                waves.array, apply, {}, waves.oversample, waves.pad_nxy
            )
            waves = replace(waves, array=array, aberrated=True)
        out = model.images_from_aberrated(waves, every).float()
        level = model.dose * model.voxel_size**2
        return level + model.scale[every][:, None, None] * (out - level)

    def _data(self, idx: torch.Tensor) -> torch.Tensor:
        """The measured images of particles ``idx``, on the model's device."""
        return self.images[idx.to(self.images.device)].to(self.device).float()

    @torch.no_grad()
    def _noise_weight(self, band: torch.Tensor) -> torch.Tensor:
        """``1 / (2 P)`` per coefficient in the band, P its ring's residual power."""
        generator = torch.Generator().manual_seed(0)
        chosen = torch.randperm(len(self.images), generator=generator)
        chosen = chosen[:_NOISE_PARTICLES].to(self.device)
        rings = int(self._ring.max()) + 1
        power = torch.zeros(rings, dtype=torch.float64, device=self.device)
        model = self.model
        for idx in chosen.split(4 * self.batchsize):
            waves = self._waves(model.rotations[idx], model.translations[idx])
            predicted = self._images(waves, idx, None)
            square = torch.fft.fft2(self._data(idx) - predicted).abs().double().square()
            power.index_add_(0, self._ring.flatten(), square.sum(0).flatten())
        count = torch.bincount(self._ring.flatten(), minlength=rings) * len(chosen)
        mean = (power / count.clamp(min=1)).float()[self._ring]
        # A coefficient and its Friedel mate are one measurement: hence 1 / 2.
        return torch.where(band, 0.5 / mean, torch.zeros_like(mean))

    @torch.no_grad()
    def _objective(
        self,
        idx: torch.Tensor,
        data: torch.Tensor,
        transfer: torch.Tensor | None,
        quaternions: torch.Tensor,
        shifts: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """The objective (B,) alone; ``data`` is the images' transform."""
        waves = self._waves(quaternions, shifts)
        residual = data - torch.fft.fft2(self._images(waves, idx, transfer))
        power = residual.real.square() + residual.imag.square()
        return (weight * power).double().sum((-2, -1))

    @torch.no_grad()
    def _finite_difference(
        self,
        idx: torch.Tensor,
        transfer: torch.Tensor | None,
        quaternions: torch.Tensor,
        shifts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The images' transforms (B, H, W) and derivatives (5, B, H, W).

        Differences in the rotation; a ramp in the shift, which is exact but
        for a magnification matrix: a warped image is no longer periodic at
        the box edge.
        """
        b = len(idx)
        axes = torch.eye(3, device=self.device, dtype=quaternions.dtype) * self._angle
        stencil = [quaternions] + [
            roma.quat_product(roma.rotvec_to_unitquat(axis.expand(b, 3)), quaternions)
            for axis in axes
        ]
        waves = self._waves(torch.cat(stencil), shifts.repeat(4, 1))
        predicted = torch.fft.fft2(self._images(waves, idx, transfer))
        del waves
        predicted = predicted.unflatten(0, (4, b))
        base = predicted[0]
        turned = (predicted[1:] - base) / self._angle
        return base, torch.cat([turned, self._ramp[:, None] * base])

    @torch.no_grad()
    def _forward_mode(
        self,
        idx: torch.Tensor,
        transfer: torch.Tensor | None,
        quaternions: torch.Tensor,
        shifts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `_finite_difference` by automatic differentiation of the forward model.

        A unit tangent in one unknown of every particle is carried through
        the model; particles do not couple, so an image's tangent is its
        response to its own unknown. Under the surface rotation the five
        share one run of the model; the others hold posed volumes, and take
        one run each.
        """
        origin = quaternions.new_zeros(len(idx), 5)
        unit = torch.eye(5, device=self.device, dtype=origin.dtype)
        unit = unit[:, None].expand(5, *origin.shape)

        def predict(unknowns: torch.Tensor) -> torch.Tensor:
            turn = roma.rotvec_to_unitquat(unknowns[:, :3])
            waves = self._waves(
                roma.quat_product(turn, quaternions), shifts + unknowns[:, 3:]
            )
            return torch.fft.fft2(self._images(waves, idx, transfer))

        if self.model.propagation.rotate_mode == "surface":
            base, jacobian = torch.func.vmap(
                lambda tangent: torch.func.jvp(predict, (origin,), (tangent,)),
                out_dims=(None, 0),
            )(unit)
        else:
            columns = []
            for tangent in unit:
                with forward_ad.dual_level():
                    dual = predict(forward_ad.make_dual(origin.clone(), tangent))
                    base, response = forward_ad.unpack_dual(dual)
                    if response is None:
                        response = torch.zeros_like(base)
                    columns.append(response)
            jacobian = torch.stack(columns)
        # A stage that drops a tangent gives a derivative of zero and no error.
        if not bool((jacobian.abs().amax((-3, -2, -1)) > 0).all()):
            raise RuntimeError("the forward model lost the derivative by a pose.")
        return base, jacobian

    @torch.no_grad()
    def _normal_equations(
        self,
        idx: torch.Tensor,
        data: torch.Tensor,
        transfer: torch.Tensor | None,
        quaternions: torch.Tensor,
        shifts: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The objective (B,), its gradient (B, 5) and Gauss-Newton matrix (B, 5, 5)."""
        responses = (
            self._forward_mode
            if self.jacobian == "forward_mode"
            else self._finite_difference
        )
        base, jacobian = responses(idx, transfer, quaternions, shifts)
        residual = data - base
        power = residual.real.square() + residual.imag.square()
        objective = (weight * power).double().sum((-2, -1))
        weighted = weight * jacobian
        gradient = -2 * (weighted.conj() * residual).real.double().sum((-2, -1)).T
        matrix = 2 * torch.einsum("abhw,cbhw->bac", weighted.conj(), jacobian).real
        return objective, gradient, matrix.double()

    def _correction(
        self, idx: torch.Tensor, quaternions: torch.Tensor, shifts: torch.Tensor
    ) -> torch.Tensor:
        """Total correction (B, 5) from the starting poses: radians, then Angstrom."""
        turn = roma.quat_product(
            quaternions, roma.quat_conjugation(self._start_rotations[idx])
        )
        moved = shifts - self._start_shifts[idx]
        return torch.cat([roma.unitquat_to_rotvec(turn), moved], dim=-1).double()

    def schedule(self, start_resolution: float | None = None) -> list[float]:
        """
        The resolution each iteration fits to, in Angstrom.

        Parameters
        ----------
        start_resolution : float, optional
            Coarser than ``max_resolution``: the band widens geometrically
            from it over `COARSE_ITERATIONS` before the `FINE_ITERATIONS` at
            the limit. None, the default, starts at the limit.
        """
        end = self.max_resolution
        if start_resolution is None or start_resolution <= end:
            return [end] * FINE_ITERATIONS
        ratio = (end / start_resolution) ** (1 / COARSE_ITERATIONS)
        coarse = [start_resolution * ratio**i for i in range(COARSE_ITERATIONS)]
        return coarse + [end] * FINE_ITERATIONS

    @torch.no_grad()
    def refine_batch(
        self, idx: torch.Tensor, resolutions: list[float]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Refine the particles ``idx`` and write their poses back to the model.

        Parameters
        ----------
        idx : torch.Tensor
            Particle indices, on the model's device.
        resolutions : list of float
            From `schedule`: one iteration each.

        Returns
        -------
        correction : torch.Tensor
            Total correction, shape (B, 5): rotation vector in radians, then
            shift in Angstrom.
        covariance : torch.Tensor
            Inverse Gauss-Newton matrix of the last iteration, shape (B, 5, 5).
        """
        model, device = self.model, self.device
        q = model.rotations[idx].clone()
        t = model.translations[idx].clone()
        b = len(idx)
        start, grow, decay = _DAMPING
        damping = torch.full((b,), start, dtype=torch.float64, device=device)
        best = torch.full((b,), float("inf"), dtype=torch.float64, device=device)
        kept_q, kept_t = q.clone(), t.clone()
        kept_g = torch.zeros(b, 5, dtype=torch.float64, device=device)
        kept_m = torch.eye(5, dtype=torch.float64, device=device).repeat(b, 1, 1)
        cap = (torch.deg2rad(torch.tensor(MAX_ROTATION_STEP)).item(), MAX_SHIFT_STEP)
        fitted: float | None = None
        weight = self._weight
        data = torch.fft.fft2(self._data(idx))
        transfer = self._transfer(idx)
        for resolution in resolutions:
            if resolution != fitted:
                # A new band is a new objective: the current point is kept.
                fitted = resolution
                weight = self._weight * (self._k <= 1 / resolution)
                best.fill_(float("inf"))
            objective, g, m = self._normal_equations(idx, data, transfer, q, t, weight)
            better = objective <= best
            best = torch.where(better, objective, best)
            kept_q = torch.where(better[:, None], q, kept_q)
            kept_t = torch.where(better[:, None], t, kept_t)
            kept_g = torch.where(better[:, None], g, kept_g)
            kept_m = torch.where(better[:, None, None], m, kept_m)
            # A rejected step is retried from the kept point, damped harder.
            damping = torch.where(better, damping * decay, damping * grow)
            damping = damping.clamp(1e-6, 1e6)
            diagonal = torch.diagonal(kept_m, dim1=1, dim2=2)
            lhs = kept_m + torch.diag_embed(damping[:, None] * diagonal)
            step = -torch.linalg.solve(lhs, kept_g[..., None])[..., 0]
            for part, longest in zip((step[:, :3], step[:, 3:]), cap, strict=True):
                part *= (longest / part.norm(dim=-1).clamp(min=1e-12)).clamp(max=1.0)[
                    :, None
                ]
            q = roma.quat_product(
                roma.rotvec_to_unitquat(step[:, :3].to(kept_q.dtype)), kept_q
            )
            t = kept_t + step[:, 3:].to(kept_t.dtype)
        # The last step has only to be judged, which needs no derivatives.
        better = self._objective(idx, data, transfer, q, t, weight) <= best
        kept_q = torch.where(better[:, None], q, kept_q)
        kept_t = torch.where(better[:, None], t, kept_t)
        model.rotations[idx] = kept_q
        model.translations[idx] = kept_t
        return self._correction(idx, kept_q, kept_t), torch.linalg.inv(kept_m)

    def refine(self, start_resolution: float | None = None) -> PoseRefinement:
        """
        Refine every particle's rotation and shift, in place on the model.

        Parameters
        ----------
        start_resolution : float, optional
            Resolution the first iteration fits to, in Angstrom, for poses
            that may be more than about half a degree off; see `schedule`.
            Default None.

        Returns
        -------
        PoseRefinement
        """
        resolutions = self.schedule(start_resolution)
        n = len(self.images)
        corrections, covariances = [], []
        batches = torch.arange(n, device=self.device).split(self.batchsize)
        report = max(1, len(batches) // 10)
        for i, idx in enumerate(batches):
            correction, covariance = self.refine_batch(idx, resolutions)
            corrections.append(correction.cpu())
            covariances.append(covariance.cpu())
            if (i + 1) % report == 0:
                done = min(n, (i + 1) * self.batchsize)
                logger.info(f"pose refinement: {done} of {n} particles")
        correction = torch.cat(corrections)
        return PoseRefinement(
            correction[:, :3], correction[:, 3:], torch.cat(covariances)
        )
