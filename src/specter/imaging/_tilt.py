"""
`TiltSeries`: one specimen volume prepared for a set of tilted views.

A tilt series images the same specimen many times, so the work that does not
depend on the tilt is done once: the ice is blended in, the mean-free-path
field read off the dry specimen, and the volume padded for the coverage the
largest tilt needs and tapered at its edges. What does depend on the tilt is
re-rendered per view: the specimen's damage after the dose of the tilts
before it, and the ice's decorrelation under its own dose.
:meth:`TiltSeries.scatter` then propagates one tilt and returns its exit
wave, which the lens and camera stages image like any other.
"""

from __future__ import annotations

import contextlib
import copy
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import roma
import torch

from specter import logger

from .._defaults import FFT_PAD_MARGIN
from .. import rotations
from .. import tilt as tilt_geometry
from ..aberrations import defocus_midplane_shift
from ..fft import RadialSpectrum
from ..ice import IceBank, RandomIcemaker, blend_ice_into_volume, resolve_icemaker
from ..ice import solvent_exposure_envelope
from ..ice._blend import DisplacedSolvent
from ..options import Interpolation
from ..potential import aperture_lowpass_isotropic
from ..progress import status
from ..random_seed import derive_seed, seeded_rng
from ..scattering import IterativeScattering
from ..settings import Deformation, Ice, Optics, Propagation, TiltGeometry
from . import _stages as stages
from ._data import Exposure, Poses, settings_group
from ._deformation import (
    Deflection,
    RigidBodies,
    burst_fraction,
    deflection_field,
    displace,
    material_rotation,
    specimen_warp,
)
from ._waves import ExitWave

__all__ = [
    "TiltCoverage",
    "TiltSeries",
    "fit_volume_to_tilt",
    "tilt_defocus_shift",
    "tilt_theta",
]


@dataclass(frozen=True)
class TiltCoverage:
    """
    The XY a tilt range needs, and what the volume it was given allows.

    Attributes
    ----------
    max_tilt_angle_deg : float
        The largest tilt of the series.
    recommended_nxy_for_max_tilt : int
        The exact geometric minimum XY for that tilt.
    edge_margin : int
        Extra pixels added on each side of that minimum.
    max_allowed_tilt_deg_for_volume : float
        The largest tilt the given volume covers without padding.
    max_allowed_nxy : int
        The largest image the given volume covers at the series' largest tilt.
    """

    max_tilt_angle_deg: float
    recommended_nxy_for_max_tilt: int
    edge_margin: int
    max_allowed_tilt_deg_for_volume: float
    max_allowed_nxy: int


def fit_volume_to_tilt(
    volume: torch.Tensor,
    desired_nxy: int,
    quaternions: torch.Tensor,
    edge_margin: int,
    taper_width: int,
    z_taper_width: int,
    pad_volume: bool,
    log: bool = True,
    canvas_nxy: int | None = None,
) -> tuple[torch.Tensor, TiltCoverage]:
    """
    Size a volume for a tilt range: reflect-pad its XY to the coverage the
    range needs when asked, then apply the edge tapers.

    The geometric minimum leaves no interpolation slack for the crop's edge
    pixels, so `edge_margin` is added before the taper, which is a separate,
    purely cosmetic apron. ``log=False`` repeats the padding silently, for a
    tilt's ice.

    Each axis is sized on its own (`tilt.estimate_required_extent`). The
    axis across the tilt axis takes the full coverage. The axis along it is
    sampled no further than the propagation canvas, so it is padded to
    `canvas_nxy` plus the same margins, and never past the other axis's
    target. A volume already wide enough along an axis is left alone there,
    so a volume built wide across the tilt axis is imaged without any
    reflected material.

    Parameters
    ----------
    volume : torch.Tensor
        ``(..., Z, Y, X)``.
    desired_nxy : int
        Size of the tilt images, in pixels.
    quaternions : torch.Tensor
        ``(n_tilts, 4)``, roma's convention.
    edge_margin : int
        Pixels added on each side of the geometric coverage.
    taper_width, z_taper_width : int
        Widths of the XY and Z cosine tapers, in voxels.
    pad_volume : bool
        Reflect-pad an axis that is too small.
    log : bool, optional
        Log the padding. Default True.
    canvas_nxy : int, optional
        Lateral size of the canvas the slices are sampled on. Default
        `desired_nxy`.

    Returns
    -------
    volume : torch.Tensor
        The padded, tapered volume.
    coverage : TiltCoverage
        What the range needs and what the input allowed.
    """
    max_tilt = tilt_geometry.infer_max_tilt_from_inputs(
        angles=None, quaternions=quaternions
    )
    nz_input = int(volume.shape[-3])
    available = (int(volume.shape[-2]), int(volume.shape[-1]))
    required = tilt_geometry.estimate_required_extent(
        desired_nxy, nz_input, roma.unitquat_to_rotmat(quaternions)
    )
    required_nxy = max(required)
    apron = 2 * int(edge_margin) + 2 * taper_width
    canvas = desired_nxy if canvas_nxy is None else canvas_nxy
    target = (
        min(required_nxy, max(required[0], canvas)) + apron,
        min(required_nxy, max(required[1], canvas)) + apron,
    )
    # The scalar coverage is that of the axes the tilts widen, the narrower
    # of them when both are; with no tilt, of the narrower axis.
    tilted = [n for n, r in zip(available, required, strict=True) if r > desired_nxy]
    available_nxy = min(tilted or available)
    coverage = TiltCoverage(
        max_tilt_angle_deg=float(max_tilt),
        recommended_nxy_for_max_tilt=required_nxy,
        edge_margin=int(edge_margin),
        max_allowed_tilt_deg_for_volume=tilt_geometry.estimate_max_allowed_tilt_deg(
            desired_nxy=desired_nxy, nz=nz_input, available_nxy=available_nxy
        ),
        max_allowed_nxy=tilt_geometry.estimate_max_allowed_nxy(
            available_nxy=available_nxy, nz=nz_input, max_tilt_angle_deg=max_tilt
        ),
    )

    if any(n < t for n, t in zip(available, target, strict=True)):
        if pad_volume:
            volume = tilt_geometry.pad_volume_xy_for_tilt(volume, target)
            if log:
                logger.info(
                    "Volume XY too small for requested tilt coverage"
                    + (" and taper" if taper_width > 0 else "")
                    + f"; padded (reflect) from {available[0]} x {available[1]} "
                    f"to {volume.shape[-2]} x {volume.shape[-1]} px in Y x X "
                    f"(micrograph_size={desired_nxy}, max tilt "
                    f"{coverage.max_tilt_angle_deg:.2f} deg, required "
                    f">={required[0]} x {required[1]} + edge_margin {edge_margin}). "
                    "The padding mirrors the volume's own edges; a tomogram "
                    "built with max_tilt_angle set is wide enough to need none."
                )
        elif log:
            logger.info(
                "Input volume XY may be too small for the requested tilt "
                f"coverage; proceeding anyway (pad_volume=False): volume "
                f"{tuple(volume.shape)}, required >={required[0]} x "
                f"{required[1]} in Y x X, max allowed tilt "
                f"~{coverage.max_allowed_tilt_deg_for_volume:.2f} deg."
            )

    if taper_width > 0 or z_taper_width > 0:
        volume = tilt_geometry.apply_volume_cosine_taper(
            volume, taper_xy=int(taper_width), taper_z=int(z_taper_width)
        )
    return volume, coverage


def tilt_theta(
    quaternion: torch.Tensor, shift: torch.Tensor, nxy: int, voxel_size: float
) -> torch.Tensor:
    """
    The affine sampling matrix of one tilt, ``(1, 3, 4)``.

    Parameters
    ----------
    quaternion : torch.Tensor
        ``(1, 4)``, roma's convention.
    shift : torch.Tensor
        ``(1, 2)`` in-plane shift in Angstrom.
    nxy : int
        Lateral size of the volume being sampled.
    voxel_size : float
        In Angstrom.
    """
    R = roma.unitquat_to_rotmat(quaternion)
    if R.ndim == 2:
        R = R.unsqueeze(0)
    T = rotations.translations_angstrom_to_torch(shift, nxy, voxel_size)
    return rotations.build_affine_matrix(R, T)


def tilt_defocus_shift(
    volume_shape: tuple[int, ...],
    theta: torch.Tensor,
    voxel_size: float,
    scattering_model: str,
) -> float:
    """
    The defocus shift for a tilt's exit wave: minus the distance from its
    exit face to the plane its nominal defocus refers to.

    Multislice propagates the tilted column's depth rather than the
    volume's, so the wave leaves half the tilted depth below the specimen's
    centre rather than half the volume's; the shift is negative for the same
    reason as `defocus_midplane_shift`'s. Zero for the models with no depth.
    """
    if scattering_model in ("projection", "ctf"):
        return 0.0
    nz = volume_shape[-3]
    nz_tilt = tilt_geometry.nz_tilt_for_pose(volume_shape, theta)
    return defocus_midplane_shift(nz, voxel_size) - (nz_tilt - nz) * voxel_size / 2.0


class _TiltSolvent:
    """
    The ice of a tilt series, rendered for one tilt's exposure at a time.

    The solvent-exposure filter acts on the unweighted ice canvas, before it
    is weighted by the free fraction of each voxel and padded for the tilt
    range. The canvas is therefore kept as its 3D spectrum and the free
    fraction beside it, so the ice for a dose costs one inverse transform,
    one product and the padding.

    Beside a damaged specimen the series also restores `displaced_mean`, the
    mean potential of the ice, to the volume the specimen occupies: the
    damage series holds the specimen less that term, so that the dose
    envelope reaches the specimen's contrast against its solvent.
    """

    def __init__(
        self,
        spectrum: RadialSpectrum,
        free: torch.Tensor,
        motion_variance: float,
        n_frames: int,
        weights: torch.Tensor | None,
        weights_max_frequency: float | None,
        fit: Callable[[torch.Tensor], torch.Tensor],
        displaced_mean: float = 0.0,
    ) -> None:
        self.displaced_mean = displaced_mean
        self.spectrum = spectrum
        self.free = free
        self.motion_variance = motion_variance
        self.n_frames = n_frames
        self.weights = weights
        self.weights_max_frequency = weights_max_frequency
        self.fit = fit

    @property
    def device(self) -> torch.device:
        """Where the spectrum and the free fraction live."""
        return self.spectrum.device

    def to(self, device: torch.device | str) -> _TiltSolvent:
        """Move the spectrum and the free fraction to `device`, in place."""
        free = self.free.to(device)
        self.spectrum.to(device)
        self.free = free
        return self

    def render(self, dose: float) -> torch.Tensor:
        """The weighted, padded ice for an exposure of `dose` e-/A^2."""
        envelope = solvent_exposure_envelope(
            dose,
            self.motion_variance,
            self.n_frames,
            self.weights,
            self.weights_max_frequency,
        )
        ice = torch.empty(
            self.spectrum.shape, device=self.device, dtype=self.spectrum.dtype
        )
        self.spectrum.filter_into(ice, envelope)
        if self.displaced_mean:
            # free * ice + (1 - free) * mean
            ice.sub_(self.displaced_mean).mul_(self.free[0]).add_(self.displaced_mean)
        else:
            ice.mul_(self.free[0])
        return self.fit(ice[None])


@dataclass(frozen=True)
class _SolventFit:
    """
    A tilt's ice fitted to its series' volume as the series' own fields were:
    padded for the tilt range, given the spline's (and the bend's) vacuum
    margin, and low-passed by the objective aperture when there is one.

    An object rather than a closure, so that a series pickles into a process
    of its own (`TiltSeries._replica`).
    """

    micrograph_size: int
    quaternions: torch.Tensor
    edge_margin: int
    taper_width: int
    z_taper_width: int
    pad_volume: bool
    canvas_nxy: int
    lift: int
    voxel_size: float
    voltage: float
    objective_aperture: float | None

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        fitted, _ = fit_volume_to_tilt(
            v,
            self.micrograph_size,
            self.quaternions,
            self.edge_margin,
            self.taper_width,
            self.z_taper_width,
            self.pad_volume,
            log=False,
            canvas_nxy=self.canvas_nxy,
        )
        if self.lift:
            fitted = torch.nn.functional.pad(fitted, (0, 0, 0, 0, self.lift, self.lift))
        if self.objective_aperture is None:
            return fitted
        with torch.no_grad():
            return aperture_lowpass_isotropic(
                fitted, self.voxel_size, self.objective_aperture, self.voltage
            )


# How `TiltSeries._residents` names its fields to the user.
_RESIDENT_NAMES = {
    "volume": "volume",
    "absorption": "absorption field",
    "_tilt_dry": "dry specimen",
    "work": "damage-spectrum scratch",
    "_solvent": "solvent remainder",
    "spectrum": "damage spectrum",
    "series": "per-tilt solvent",
}


# Vacuum slices above and below a volume read through a cubic B-spline: the
# coefficients decay by 0.27 per voxel past a face, to 3e-5 after eight.
_SPLINE_MARGIN = 8


def _draw_deflection(
    deformation: Deformation, half_width: float, voxel_size: float, seed: int | None
) -> Deflection | None:
    """A series' deflection over a footprint `half_width` A wide each way."""
    generator = None
    if seed is not None and deformation.model == "random":
        generator = torch.Generator().manual_seed(
            derive_seed(seed, 0, stages.SEED_STAGE_DEFORMATION)
        )
    return deflection_field(deformation, half_width, voxel_size, generator)


class TiltSeries:
    """
    One specimen volume prepared for a set of tilted views.

    Built once per series by :meth:`~specter.imaging.Sample.tilt_series`;
    :meth:`scatter` then propagates one tilt at a time. Holds state between
    tilts (the exposure the volume was last rendered for, where the volume
    lives), so unlike the other image-formation objects it is not frozen.

    Parameters
    ----------
    volume : torch.Tensor
        The dry specimen, ``(1, Z, Y, X)``, at its true Z extent: the
        defocus is measured from its midplane to its Z face.
    voxel_size : float
        In Angstrom.
    poses : Poses
        One pose per tilt, in acquisition order.
    exposure : Exposure
        One exposure per tilt (:meth:`Exposure.tilt_series`).
    voltage : float
        Accelerating voltage in kV.
    micrograph_size : int
        Size of each tilt image, in pixels.
    ice : Ice, optional
        Ice blended into the volume before any padding; ``thickness`` is
        ignored, since the volume's Z extent is the specimen's.
    icemaker : IceBank or RandomIcemaker, optional
        A prebuilt icemaker for that blend.
    damaged : bool, optional
        Damage the specimen, not its ice, per tilt: tilt ``i`` sees the
        specimen's contrast against its ice under the envelope of its own
        dose after the tilts before it. Default False.
    tilt : TiltGeometry, optional
        Tilt axis and the XY/Z cosine tapers.
    deformation : Deformation, optional
        The specimen's beam-induced bending. Tilt ``i`` samples the volume
        bent to the exposure at the middle of its own, its pre-exposure plus
        half its dose. The bend is centred on the volume's rotation centre,
        its midplane the volume's middle z slice, and the volume gains its
        height in vacuum above and below. Default: rigid.
    rigid_bodies : RigidBodies, optional
        The parts of the specimen the bend displaces and turns without
        straining, labelled on `volume`'s grid
        (:meth:`RigidBodies.from_labels`); everything else follows the
        film. Default: the whole specimen follows the film.
    interpolation : {"cubic", "linear"}, optional
        How a tilt reads the volume between its voxels. ``"cubic"``
        interpolates with a cubic B-spline, and ``volume`` and ``absorption``
        then hold the spline's coefficients, with eight slices of vacuum
        added above and below for them to decay in; ``"linear"`` is
        trilinear, which takes about 0.6 of the time per tilt and keeps 0.5
        of the power at a period of 2.5 voxels where the spline keeps 0.9.
        Default ``"cubic"``.
    edge_margin : int, optional
        Pixels added on each side of the geometric coverage. Default 8.
    pad_volume : bool, optional
        Reflect-pad the volume's XY when it is too small for the coverage.
        Default True.
    fft_pad_margin : int, optional
        Zero-filled headroom of the multislice canvas under ``pad_fft``,
        which a tilt series takes by default. Zeros rather than reflection,
        since a tilted slice's flanks are vacuum rather than continuing ice,
        and reflecting would fabricate density there. A uniform slab at 60
        degrees images 16% off flat at the frame edge with no margin, 1.0%
        at 16 px and 0.3% at 32 px: the oversampled slice interpolation rings
        from the frame join in proportion to one over the margin. Default 32.
    absorption : torch.Tensor, optional
        An explicit nonnegative imaginary potential matching `volume`; it
        supplies all absorption, and the mean-free-path settings are not
        used to build one. Requires multislice with ``alpha=0``.
    seed : int, optional
        Run seed for the ice draw, ``(seed, 0, ice stage)``.
    objective_aperture : float, optional
        Aperture semi-angle in mrad, charged as absorption; requires
        ``absorption_model="inelastic_mfp"``.
    log : bool, optional
        Log the padding and the ice blend. Default True.
    propagation : Propagation, optional
        How the exit wave is computed, or its fields as keywords
        (``scattering_model``, ``alpha``, ``absorption_model``,
        ``oversample``, ``pad_fft``, ...).

    Notes
    -----
    See the class Notes of the generator this replaces for the measurements
    behind the padding, the margins and the absorption field, which is a
    constant over the volume's box rather than a scalar: a tilted slice
    extends past the rotated slab into vacuum, where nothing may absorb.

    With `damaged`, the per-tilt damage envelope is built from the critical
    exposure of Grant & Grigorieff [1]_.

    References
    ----------
    .. [1] Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
       single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
       *eLife*, 4, e06980. https://doi.org/10.7554/eLife.06980
    """

    def __init__(
        self,
        volume: torch.Tensor,
        voxel_size: float,
        poses: Poses,
        exposure: Exposure,
        *,
        voltage: float,
        micrograph_size: int,
        ice: Ice = Ice(),
        icemaker: IceBank | RandomIcemaker | None = None,
        damaged: bool = False,
        tilt: TiltGeometry = TiltGeometry(),
        deformation: Deformation = Deformation(),
        rigid_bodies: RigidBodies | None = None,
        interpolation: Interpolation = "cubic",
        edge_margin: int = 8,
        pad_volume: bool = True,
        fft_pad_margin: int = FFT_PAD_MARGIN,
        absorption: torch.Tensor | None = None,
        seed: int | None = None,
        objective_aperture: float | None = None,
        log: bool = True,
        propagation: Propagation | None = None,
        **settings: Any,
    ) -> None:
        p = settings_group(Propagation, propagation, settings)
        stages.check_objective_aperture(p, objective_aperture)
        mfp = p.absorption_model == "inelastic_mfp"
        if (mfp or absorption is not None) and (
            p.scattering_model != "multislice" or p.alpha != 0
        ):
            raise ValueError(
                "a tilt series' absorption field (absorption_model="
                "'inelastic_mfp' or an explicit absorption) requires "
                "multislice and alpha=0"
            )
        if absorption is not None and (
            absorption.shape != volume.shape
            or absorption.dtype != volume.dtype
            or absorption.device != volume.device
            or not absorption.is_floating_point()
            or not torch.isfinite(absorption).all()
            or (absorption < 0).any()
        ):
            raise ValueError(
                "absorption must be finite, nonnegative, real and match the "
                "volume's shape, dtype and device"
            )
        self.voxel_size = voxel_size
        self.voltage = voltage
        self.poses = poses
        self.exposure = exposure
        self.nxy = micrograph_size
        self.propagation = p
        self.damaged = damaged
        self.interpolation = interpolation
        self.deformation = deformation
        if rigid_bodies is not None and rigid_bodies.shape != volume.shape[-3:]:
            raise ValueError(
                f"rigid_bodies were labelled on a {rigid_bodies.shape} volume, "
                f"but the specimen is {tuple(volume.shape[-3:])}"
            )
        self.rigid_bodies = rigid_bodies
        n_tilts = len(poses)
        self.doses = exposure.doses(n_tilts)
        self.pre_exposure = (
            exposure.pre_exposure
            if exposure.pre_exposure is not None
            else torch.zeros(n_tilts)
        )

        volume_icemaker = resolve_icemaker(
            ice.model,
            voxel_size,
            nxy=(volume.shape[-2], volume.shape[-1]),
            nz=volume.shape[-3],
            ice_cache_dir=ice.cache_dir,
            icemaker=icemaker,
            parameterization=ice.parameterization,
        )
        has_ice = volume_icemaker is not None
        # Read off the DRY specimen, before ice is blended into it.
        removal = stages.resolve_removal_mfps(
            p, Optics(objective_aperture=objective_aperture), voltage
        )
        if absorption is None and removal is not None:
            if removal.inelastic_specimen is not None or has_ice:
                with torch.no_grad():
                    absorption = stages.mfp_absorption_field(
                        volume, voxel_size, removal, has_solvent=has_ice
                    )
        self.filters_solvent = has_ice and ice.motion_variance is not None
        per_tilt_solvent = self.filters_solvent and not bool(
            torch.all(self.doses == self.doses[0])
        )
        captured: list[RadialSpectrum] = []
        ice_mean: list[float] = []
        ice_filter: Callable[[torch.Tensor], None] | None = None
        if per_tilt_solvent:

            def capture(canvas: torch.Tensor) -> None:
                # Keep the unweighted ice as its spectrum and let the blend
                # weight a canvas of ones: what it adds is then the free
                # fraction of every voxel.
                ice_mean.append(float(canvas.mean(dtype=torch.float64)))
                captured.append(RadialSpectrum(canvas[0], voxel_size))
                canvas.fill_(1.0)

            ice_filter = capture
        elif self.filters_solvent:
            # Every tilt has the same dose, so one filtered ice serves all.
            ice_filter = stages.solvent_exposure_filter(
                ice, exposure, voxel_size, float(self.doses[0])
            )
        dry = volume if damaged else None
        blended = volume
        if has_ice:
            seeded = (
                contextlib.nullcontext()
                if seed is None
                else seeded_rng(derive_seed(seed, 0, stages.SEED_STAGE_ICE))
            )
            if log:
                logger.info(f"Adding ice to volume using {ice.model} model")
            with (
                seeded,
                torch.no_grad(),
                status("Tiling ice volume", disable=not log),
            ):
                blended = blend_ice_into_volume(
                    volume,
                    cast(IceBank | RandomIcemaker, volume_icemaker),
                    voxel_size,
                    relax_steps=ice.relax_steps,
                    ice_filter=ice_filter,
                )
        free: torch.Tensor | None = None
        displaced_mean = 0.0
        if per_tilt_solvent:
            # The specimen is padded without its ice, which each tilt adds.
            free = blended.sub_(volume)
            del blended
            if damaged:
                # The dose envelope acts on the specimen's contrast: the
                # damage series holds the specimen less the mean potential
                # of the ice it displaces, which each tilt's ice restores.
                displaced_mean = ice_mean[0]
                with torch.no_grad():
                    dry = (1.0 - free).mul_(-displaced_mean).add_(volume)
        else:
            if damaged and has_ice:
                # As above, with the displaced ice left in the fixed solvent.
                with torch.no_grad():
                    added = float(blended.sum(dtype=torch.float64)) - float(
                        volume.sum(dtype=torch.float64)
                    )
                    dry = DisplacedSolvent(volume, voxel_size, added).add_(
                        volume.clone(), -1.0
                    )
            volume = blended

        # The bend is tabulated over the footprint the tilts sample, known
        # once the volume is fitted to them, and lifts the specimen by up to
        # its height, so the volume gains that much vacuum above and below,
        # or the material lifted past a face would be lost. Symmetric, so
        # the midplane and the rotation centre stay where they were; the
        # defocus shift is measured from the midplane to whichever face the
        # volume has, so vacuum leaves every image unchanged.
        self._half_depth = volume.shape[-3] * voxel_size / 2.0
        self.deflection: Deflection | None = None
        # A spline's coefficients ring past a face the specimen reaches, as
        # its ice does in z, and what falls outside the volume is lost, which
        # would add 0.2 voxels of material per face. The same vacuum holds it.
        lift = _SPLINE_MARGIN if interpolation == "cubic" else 0
        drawn = False

        canvas_nxy = micrograph_size + (2 * fft_pad_margin if p.pads(True) else 0)

        def fit(v: torch.Tensor, log: bool = log) -> torch.Tensor:
            nonlocal lift, drawn
            fitted, coverage = fit_volume_to_tilt(
                v,
                micrograph_size,
                poses.quaternions,
                edge_margin,
                tilt.taper_width,
                tilt.z_taper_width,
                pad_volume,
                log=log,
                canvas_nxy=canvas_nxy,
            )
            self.coverage = coverage
            if not drawn:
                drawn = True
                self.deflection = _draw_deflection(
                    deformation,
                    max(fitted.shape[-2:]) * voxel_size / 2.0,
                    voxel_size,
                    seed,
                )
                if self.deflection is not None:
                    self.deflection.check_depth(self._half_depth)
                    lift += math.ceil(self.deflection.max_height / voxel_size) + 1
            if lift:
                fitted = torch.nn.functional.pad(fitted, (0, 0, 0, 0, lift, lift))
            return fitted

        def lowpass(v: torch.Tensor) -> torch.Tensor:
            # Isotropic in 3D, so that it commutes with every tilt.
            if objective_aperture is None:
                return v
            with torch.no_grad():
                return aperture_lowpass_isotropic(
                    v, voxel_size, objective_aperture, voltage
                )

        volume = lowpass(fit(volume))
        if dry is not None:
            dry = lowpass(fit(dry, log=False))
        if absorption is not None:
            absorption = fit(absorption, log=False)
        self.nz = volume.shape[-3]

        self._solvent_series: _TiltSolvent | None = None
        if per_tilt_solvent:
            assert free is not None and ice.motion_variance is not None
            self._solvent_series = _TiltSolvent(
                captured[0],
                free,
                ice.motion_variance,
                exposure.n_frames or 1,
                exposure.weights,
                exposure.weights_max_frequency,
                _SolventFit(
                    micrograph_size,
                    poses.quaternions,
                    edge_margin,
                    tilt.taper_width,
                    tilt.z_taper_width,
                    pad_volume,
                    canvas_nxy,
                    lift,
                    voxel_size,
                    voltage,
                    objective_aperture,
                ),
                displaced_mean,
            )
            del free, captured

        # The damage series: the specimen's contrast kept as its spectrum,
        # damaged per tilt with one inverse transform, plus the remainder of
        # the volume, which is the ice weighted by the undamaged specimen's
        # occupancy and the mean ice potential over the specimen.
        self._spectrum: RadialSpectrum | None = None
        self._solvent: torch.Tensor | None = None
        self._rendered: tuple[float, float] | None = None
        if dry is not None:
            if volume is dry or volume.data_ptr() == dry.data_ptr():
                # Rendered into for every tilt: never the caller's tensor.
                volume = volume.clone()
            with torch.no_grad():
                self._spectrum = RadialSpectrum(dry[0], voxel_size)
                if has_ice and not per_tilt_solvent:
                    self._solvent = volume - dry
            del dry
        # A volume read through a cubic B-spline is kept as the spline's
        # coefficients: solved here when it is rendered once, and after each
        # render otherwise. Solved in place: the spline's vacuum margin has
        # already made both tensors this series' own.
        self._cubic = interpolation == "cubic"
        self.volume = volume
        self.absorption = absorption
        if self._cubic:
            if absorption is not None:
                rotations.cubic_bspline_coefficients_(absorption)
            if self._spectrum is None and self._solvent_series is None:
                rotations.cubic_bspline_coefficients_(self.volume)
        # With a per-tilt solvent and no damage, the padded dry specimen is
        # kept beside the volume to add each tilt's ice to.
        self._solvent_dose: float | None = None
        self._tilt_dry: torch.Tensor | None = None
        if self._solvent_series is not None and self._spectrum is None:
            self._tilt_dry = self.volume
            self.volume = torch.empty_like(self._tilt_dry)
            self._render_solvent(float(self.doses[0]))

        self.scattering = IterativeScattering(
            micrograph_size,
            voxel_size,
            voltage,
            scattering_model=p.scattering_model,
            klim=p.klim,
            oversample=p.oversample,
            crop=False,
            alpha=p.alpha,
            ews_curvature_sign=p.ews_curvature_sign,
            progressbars=False,
            roi_padding_mode="zeros",
            pad_fft=p.pads(True),
            fft_pad_margin=fft_pad_margin,
            # The margin carries on through the transfer function; the image
            # is cropped to the field at the detector.
            keep_pad=True,
        )
        self.scattering.interpolation = interpolation
        # Placement (see `place`): how many of `_residents` are on the
        # compute device, and a cap on the device bytes they may take
        # together, None for what the device has free.
        self._kept: int | None = None
        self._kept_device: torch.device | None = None
        self._reported: int | None = None
        self._homes: dict[str, torch.device] = {}
        self._compute: torch.device = self.volume.device
        self._device_budget: int | None = None
        self._volume_shared = False

    def __len__(self) -> int:
        return len(self.poses)

    # ------------------------------------------------------------------ #
    # Per-tilt rendering                                                   #
    # ------------------------------------------------------------------ #

    def _render_solvent(self, dose: float) -> None:
        """Put the ice for an exposure of `dose` into the volume, once per dose."""
        if self._solvent_dose == dose:
            return
        assert self._solvent_series is not None
        with torch.no_grad():
            solvent = self._solvent_series.render(dose)
            if self._tilt_dry is None:
                self._solvent = solvent.to(self._home("_solvent"))
                self._rendered = None
            else:
                solvent = solvent.to(self.volume.device)
                if self._tilt_dry.device == self.volume.device:
                    torch.add(self._tilt_dry, solvent, out=self.volume)
                else:
                    self.volume.copy_(self._tilt_dry).add_(solvent)
                if self._cubic:
                    rotations.cubic_bspline_coefficients_(self.volume)
            del solvent
        self._solvent_dose = dose

    def _render_exposure(self, dose: float, pre_exposure: float) -> None:
        """Write the specimen damaged for one exposure into the volume, once."""
        key = (dose, pre_exposure)
        if self._rendered == key:
            return
        spectrum = cast(RadialSpectrum, self._spectrum)
        envelope = self.exposure.damage_envelope(dose, pre_exposure, self.voltage)
        with torch.no_grad():
            # The transforms run on the compute device. Whichever of the
            # spectrum, its scratch, the remainder and the volume are on the
            # host are streamed through it a block at a time.
            spectrum.filter_into(
                self.volume[0],
                envelope,
                add=None if self._solvent is None else self._solvent[0],
                device=self._compute,
            )
            if self._cubic:
                rotations.cubic_bspline_coefficients_(self.volume)
        self._rendered = key

    # ------------------------------------------------------------------ #
    # Placement                                                            #
    # ------------------------------------------------------------------ #

    def _residents(self) -> list[tuple[str, int]]:
        """
        The series' volume-sized fields and their sizes in bytes, in the order
        they are kept on the compute device: the first leave it last.

        The propagator reads the volume and the absorption every slice, and
        streaming either from the host fetches a bounding box of each tilted
        slice, most of the volume at high tilt. The rest are read once per
        tilt, by the render, and streamed a block at a time when they are not
        resident: the spectrum and the remainder cost one volume of transfer
        each, the scratch two, and the per-tilt solvent a render on the host.
        """
        size = self.volume.nbytes
        ranked = [("volume", size)]
        if self.absorption is not None:
            ranked.append(("absorption", size))
        if self._tilt_dry is not None:
            ranked.append(("_tilt_dry", size))
        spectrum = self._spectrum
        if spectrum is not None:
            ranked.append(("work", spectrum.nbytes))
        if self._solvent is not None or (
            self._solvent_series is not None and self._tilt_dry is None
        ):
            ranked.append(("_solvent", size))
        if spectrum is not None:
            ranked.append(("spectrum", spectrum.nbytes))
        series = self._solvent_series
        if series is not None:
            # Its spectrum and scratch, the free fraction, and the render's
            # unpadded ice and padded copy.
            ranked.append(("series", 2 * series.spectrum.nbytes + 3 * size))
        return ranked

    def _field_device(self, name: str) -> torch.device | None:
        if name == "work":
            return cast(RadialSpectrum, self._spectrum).work_device
        if name == "spectrum":
            return cast(RadialSpectrum, self._spectrum).device
        if name == "series":
            return cast(_TiltSolvent, self._solvent_series).device
        t = getattr(self, name)
        return None if t is None else t.device

    def _move(self, name: str, device: torch.device) -> None:
        if name == "volume" and self._volume_shared:
            # A replica's volume is rendered into: its own buffer, where it
            # is placed, never the tensor it shares with its source.
            shared = self.volume
            self.volume = torch.empty(shared.shape, dtype=shared.dtype, device=device)
            self._volume_shared = False
            return
        if self._field_device(name) in (None, device):
            return
        spectrum = self._spectrum
        if name == "work":
            assert spectrum is not None
            spectrum.place(spectrum.device, device)
        elif name == "spectrum":
            assert spectrum is not None
            spectrum.place(device, spectrum.work_device)
        elif name == "series":
            cast(_TiltSolvent, self._solvent_series).to(device)
        else:
            setattr(self, name, getattr(self, name).to(device))

    def _home(self, name: str) -> torch.device:
        """Where `name` is placed: the compute device, or the host."""
        return self._homes.get(name, self.volume.device)

    def _workspace(self) -> int:
        """Device bytes to leave free beside the resident fields."""
        s = self.scattering
        canvas = s.padded_nxy if s.pad_fft else s.nxy
        fine = canvas * self.propagation.oversample
        # Wave, transmission, propagator and FFT buffers on the fine grid,
        # the sampled slices and their cubic fetches on the canvas, and the
        # render's blocks, with room for the allocator's fragmentation.
        return (1 << 30) + 16 * 8 * fine * fine

    def _fit(self, ranked: list[tuple[str, int]], device: torch.device) -> int:
        """How many of `ranked`, in order, fit on `device` together."""
        held = sum(n for name, n in ranked if self._field_device(name) == device)
        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        available = free + cached + held - self._workspace()
        if self._device_budget is not None:
            available = min(available, self._device_budget)
        kept, total = 0, 0
        for _, n in ranked:
            total += n
            if total > available:
                break
            kept += 1
        return kept

    def place(self, device: torch.device | str) -> None:
        """
        Put as many of the volume and the fields paired with it on `device` as
        fit there, in the order of `_residents`, and keep the rest on the
        host, streamed from it per tilt.
        """
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._compute = device
        ranked = self._residents()
        if device.type != "cuda":
            kept = len(ranked)
        else:
            if self._kept is None or self._kept_device != device:
                self._kept = self._fit(ranked, device)
                self._kept_device = device
            kept = self._kept
        host = torch.device("cpu")
        homes = {
            name: device if i < kept else host for i, (name, _) in enumerate(ranked)
        }
        # Off the device first, so that what comes on finds the room.
        for name, _ in reversed(ranked):
            if homes[name] == host:
                self._move(name, host)
        for i, (name, _) in enumerate(ranked):
            if homes[name] != device:
                continue
            try:
                self._move(name, device)
            except torch.cuda.OutOfMemoryError:
                self._kept = i
                for later, _ in ranked[i:]:
                    homes[later] = host
                    self._move(later, host)
                torch.cuda.empty_cache()
                break
        self._homes = homes
        if device.type == "cuda" and self._kept is not None:
            self._report_host(ranked)
        # The propagator runs on the compute device whether or not the volume
        # fitted there: off the device it fetches geometry-bounded blocks
        # per z-chunk, so device memory stays bounded by the query geometry.
        self.scattering.to(device)

    def _replica(self) -> TiltSeries:
        """
        A copy of the series to image other tilts with on another device.

        The copy shares every field it only reads (the absorption, the
        spectra, the solvent remainder, the dry specimen and the geometry), so
        a field both keep on the host is held once. It owns what changes per
        tilt: the volume each tilt is rendered into when the series renders
        one, its propagator, the spectra's scratch and its placement. Placing
        it on a device copies the shared fields that fit there.

        Returns
        -------
        TiltSeries
            Imaging every tilt as this series does.
        """
        twin = copy.copy(self)
        twin.scattering = copy.deepcopy(self.scattering)
        if self._spectrum is not None:
            twin._spectrum = copy.copy(self._spectrum)
            twin._spectrum._work = None
            twin._spectrum._work_device = None
        series = self._solvent_series
        if series is not None:
            twin._solvent_series = copy.copy(series)
            twin._solvent_series.spectrum = copy.copy(series.spectrum)
            twin._solvent_series.spectrum._work = None
            twin._solvent_series.spectrum._work_device = None
            if self._tilt_dry is None:
                twin._solvent = None
        twin._volume_shared = self._spectrum is not None or self._tilt_dry is not None
        twin._rendered = None
        twin._solvent_dose = None
        twin._kept = None
        twin._kept_device = None
        twin._reported = None
        twin._homes = {}
        return twin

    def _evict(self) -> bool:
        """Take one more field off the device; False if none is left on it."""
        if not self._kept:
            return False
        self._kept -= 1
        torch.cuda.empty_cache()
        return True

    def _report_host(self, ranked: list[tuple[str, int]]) -> None:
        kept = cast(int, self._kept)
        if kept == self._reported:
            return
        self._reported = kept
        on_host = [_RESIDENT_NAMES[name] for name, _ in ranked[kept:]]
        if not on_host:
            return
        if kept < 1 + (self.absorption is not None):
            warnings.warn(
                f"the tilt series' {', '.join(on_host)} do not fit on the "
                "device; streaming them from the host. The propagator then "
                "copies a bounding box of each tilted slice to the device, "
                "which is many times slower.",
                stacklevel=4,
            )
        else:
            logger.info(
                f"Tilt series: {', '.join(on_host)} kept on the host and "
                "streamed through the device per tilt"
            )

    # ------------------------------------------------------------------ #
    # Deformation                                                          #
    # ------------------------------------------------------------------ #

    def bend_fraction(self, i: int) -> float:
        """
        The fraction of the specimen's full bend tilt `i` sees: the burst
        reached at the middle of its exposure, its pre-exposure plus half
        its dose. Zero for a rigid specimen.
        """
        if self.deflection is None:
            return 0.0
        dose = float(self.pre_exposure[i]) + float(self.doses[i]) / 2.0
        return burst_fraction(dose, self.deformation.burst_dose)

    def displaced(self, points: torch.Tensor, i: int) -> torch.Tensor:
        """
        Where the bend has carried specimen points by tilt `i`.

        Parameters
        ----------
        points : torch.Tensor
            ``(..., 3)`` positions in the undeformed specimen, ``(x, y, z)``
            in Angstrom from voxel ``(nz // 2, ny // 2, nx // 2)`` of the
            volume the series was built from, the rotation centre; the bend's
            midplane is that voxel's z slice.
        i : int
            The tilt.

        Returns
        -------
        torch.Tensor
            The positions in the deformed specimen tilt `i` imaged, in the
            same frame; `points` unchanged for a rigid specimen.
        """
        if self.deflection is None:
            return points
        return displace(
            self.deflection,
            self.bend_fraction(i),
            points,
            self._half_depth,
            self.rigid_bodies,
        )

    def rotation(self, points: torch.Tensor, i: int) -> torch.Tensor:
        """
        How the bend has turned the material at specimen points by tilt `i`.

        Parameters
        ----------
        points : torch.Tensor
            ``(..., 3)`` positions in the undeformed specimen, in the frame of
            `displaced`.
        i : int
            The tilt.

        Returns
        -------
        torch.Tensor
            ``(..., 3, 3)`` rotations, applied to a vector on the left: a
            particle's template-to-specimen rotation ``R`` becomes
            ``rotation @ R``. The identity for a rigid specimen.
        """
        if self.deflection is None:
            eye = torch.eye(3, dtype=points.dtype, device=points.device)
            return eye.expand(*points.shape[:-1], 3, 3)
        return material_rotation(
            self.deflection, self.bend_fraction(i), points, self.rigid_bodies
        )

    # ------------------------------------------------------------------ #
    # Scattering                                                           #
    # ------------------------------------------------------------------ #

    def scatter(
        self,
        i: int,
        *,
        series: int = 0,
        slice_batchsize: int = 1,
        device: torch.device | str | None = None,
    ) -> ExitWave:
        """
        Propagate tilt `i` and return its exit wave.

        Parameters
        ----------
        i : int
            The tilt, in acquisition order.
        series : int, optional
            Which series of the run this is; the noise is drawn from
            ``(seed, series, detector stage, i)``. Default 0.
        slice_batchsize : int, optional
            Slices propagated together. Default 1.
        device : torch.device or str, optional
            Where to compute; the volume is placed there if it fits.
            Default the volume's device.

        Returns
        -------
        ExitWave
            With the defocus referenced to the tilted column's midplane.
        """
        device = torch.device(device) if device is not None else self.volume.device
        while True:
            self.place(device)
            try:
                wave = self._propagate(i, series, device, slice_batchsize)
                break
            except torch.cuda.OutOfMemoryError:
                # Nothing drawn at random has happened yet, and a partial
                # render is redone, so the tilt is retried as it was.
                if not self._evict():
                    raise
        return wave

    def _propagate(
        self, i: int, series: int, device: torch.device, slice_batchsize: int
    ) -> ExitWave:
        """Render tilt `i`'s volume and propagate it, wherever it is placed."""
        if self._solvent_series is not None:
            self._render_solvent(float(self.doses[i]))
        if self._spectrum is not None:
            self._render_exposure(float(self.doses[i]), float(self.pre_exposure[i]))
        volume = self.volume

        theta = tilt_theta(
            self.poses.quaternions[i].unsqueeze(0).to(device),
            self.poses.shifts[i].unsqueeze(0).to(device),
            self.volume.shape[-1],
            self.voxel_size,
        )
        self.scattering.warp = specimen_warp(
            self.deflection,
            self.bend_fraction(i),
            self.voxel_size,
            self._half_depth,
            self.rigid_bodies,
        )
        if self.absorption is None:
            wave = self.scattering(volume, theta, slice_batchsize=slice_batchsize)
        else:
            wave = self.scattering.multislice_absorptive(
                volume, self.absorption, theta, slice_batchsize=slice_batchsize
            )
        p = self.propagation
        linear = p.scattering_model == "ctf"
        shift = tilt_defocus_shift(
            tuple(volume.shape), theta, self.voxel_size, p.scattering_model
        )
        return ExitWave(
            array=wave,
            pixel_size=self.voxel_size,
            voltage=self.voltage,
            nxy=self.nxy,
            pad_nxy=self.scattering.output_nxy,
            oversample=1 if linear else p.oversample,
            defocus_shift=shift,
            ids=torch.tensor([series]),
            tilt=i,
            linear=linear,
            alpha=p.alpha,
            damaged=self.damaged,
            solvent_filtered=self.filters_solvent,
        )
