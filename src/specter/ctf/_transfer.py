"""Applies a torch-ctf-computed transfer function to a complex exit wave.

The piece torch-ctf deliberately doesn't provide: multiplying a computed
CTF into an actual wavefunction's Fourier transform (fft2 -> multiply ->
ifft2), plus specter's envelope stack, which has no torch-ctf equivalent
(that functionality lives in the separate, not-yet-adopted teamtomo
package torch-fourier-filter -- see aberrations._envelopes' own docstring).
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn
from torch_ctf import (
    apply_even_zernikes,
    apply_odd_zernikes,
    calc_LPP_phase,
    calculate_total_phase_shift,
)

from ..aberrations import (
    b_envelope,
    cc_envelope,
    cs_envelope,
    dose_envelope,
    resolve_phase_plate,
)
from .._defaults import DELTA_I_I, DELTA_V_V, ENERGY_SPREAD_EV
from ..constants import energy_to_wavelength
from ..fft import fft2, ifft2
from ._parameters import CTFParameters
from specter.options import AberrationModel, PhasePlate


class TransferFunction(nn.Module):
    """Applies a :class:`CTFParameters`-driven torch-ctf transfer function
    to a complex exit wave.

    Replaces ``aberrations.Aberration``'s phase-computation internals with
    torch-ctf, while keeping the parts torch-ctf doesn't provide (envelope
    application, the actual fft2/multiply/ifft2 step) local to specter.

    Parameters
    ----------
    n_pixels : int
        Exit wave side length in pixels.
    pixel_size : float
        Pixel size in Å.
    aberration_model : {"nonlinear", "linear"}, optional
        ``"nonlinear"`` returns the full complex aberrated wave;
        ``"linear"`` returns its negated imaginary part, the weak-phase
        contrast of a real projected potential (``aberrations.Aberration``
        forms the same image from the negated real part of a transfer
        function offset by ``acos(alpha)``). Both use the *complex* torch-ctf
        transfer function (``return_complex_ctf=True``), matching
        ``aberrations.Aberration``'s existing behaviour exactly. Adopting
        torch-ctf's dedicated real ``-sin(chi)`` weak-phase-object formula
        for a genuine projection-approximation exit wave is a deliberate,
        separate follow-up -- not done here, to keep this class a faithful,
        testable like-for-like replacement first.
    specimen_absorption : bool, optional
        If True (default), amplitude contrast is assumed to already be
        baked into the exit wave via ``potential.apply_amplitude_contrast``
        (specter's default: alpha=0.1) *before* this transfer function is
        ever applied. Any nonzero ``ctf_params.amplitude_contrast`` is
        therefore zeroed here (with a warning) to avoid double-counting
        the same physical effect once at the specimen level and again at
        the lens level -- see the amplitude-contrast design discussion.
        Set False only when the exit wave came from a potential with no
        absorption applied upstream (e.g. alpha=0 was used everywhere).
    bfactor : float | torch.Tensor, optional
        Isotropic B-factor envelope in Å². None (default) disables
        it.
    convergence_angle : float, optional
        Beam convergence semi-angle in milliradians, used for the Cs
        (spatial coherence) envelope. None (default) disables it. Matches
        ``aberrations.Aberration``'s constructor-level convenience exactly.
    cc : float, optional
        Chromatic aberration coefficient in Å, used for the Cc
        (temporal coherence) envelope. None (default) disables it.
    energy_spread : float, optional
        FWHM of the beam energy spread in eV, used by the Cc envelope.
        Default 0.7.
    deltaV_V : float, optional
        Relative high-voltage instability, used by the Cc envelope.
        Default 0.06e-6.
    deltaI_I : float, optional
        Relative objective-lens current instability, used by the Cc
        envelope. Default 0.01e-6.
    dose_envelope : bool, optional
        Whether to apply the Grant & Grigorieff (2015) radiation-damage
        envelope, using ``ctf_params.dose`` (see :class:`CTFParameters`).
        Default False.
    dose_weighted : bool, optional
        Whether the image stands for an exposure-filtered movie sum (True,
        default) or a plain sum of frames (False). See
        :func:`specter.aberrations.dose_envelope`.
    phase_plate : {"ideal", "volta", "laser"}, optional
        How ``ctf_params.phase_shift`` reaches each frequency. ``"ideal"``
        shifts every frequency by the full amount, the nonlinear model's DC
        pinned to 1. ``"volta"`` shifts frequency k by
        ``phase_shift * (1 - exp(-k^2 / (2 r^2)))``, so frequencies below the
        cut-on r travel with the unscattered beam (see
        :func:`specter.aberrations.phase_plate_cuton_profile`). ``"laser"`` is
        the laser phase plate of ``ctf_params.lpp_params``, which it requires.
        None (default) is ``"laser"`` for parameters that carry
        ``lpp_params`` and ``"ideal"`` otherwise.
    phase_plate_cuton : float, optional
        The Volta cut-on r in 1/Å, ``"volta"`` only. None takes 0.005, the
        default of Parakeet 0.4.7.

    References
    ----------
    .. [1] torch-ctf (v0.6.0): CTF functions for cryo-EM in torch. teamtomo.
       https://github.com/teamtomo/torch-ctf
    .. [2] Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
       single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
       *eLife*, 4, e06980. https://doi.org/10.7554/eLife.06980
    """

    def __init__(
        self,
        n_pixels: int,
        pixel_size: float,
        aberration_model: AberrationModel = "nonlinear",
        specimen_absorption: bool = True,
        bfactor: float | torch.Tensor | None = None,
        convergence_angle: float | None = None,
        cc: float | None = None,
        energy_spread: float = ENERGY_SPREAD_EV,
        deltaV_V: float = DELTA_V_V,
        deltaI_I: float = DELTA_I_I,
        dose_envelope: bool = False,
        dose_weighted: bool = True,
        phase_plate: PhasePlate | None = None,
        phase_plate_cuton: float | None = None,
    ) -> None:
        super().__init__()
        if aberration_model not in ("nonlinear", "linear"):
            raise ValueError(f"Unknown aberration_model: {aberration_model!r}")
        # Checked here without the laser settings, which travel in
        # CTFParameters and are matched against the mode on every call.
        laser_stand_in: dict[str, float] | None = {} if phase_plate == "laser" else None
        resolved, phase_plate_cuton = resolve_phase_plate(
            phase_plate, phase_plate_cuton, laser_stand_in
        )
        self.phase_plate: PhasePlate | None = None if phase_plate is None else resolved
        self.phase_plate_cuton = phase_plate_cuton
        self.n_pixels = n_pixels
        self.pixel_size = pixel_size
        self.aberration_model = aberration_model
        self.specimen_absorption = specimen_absorption
        self.convergence_angle = convergence_angle
        self.cc = cc
        self.energy_spread = energy_spread
        self.deltaV_V = deltaV_V
        self.deltaI_I = deltaI_I
        self.dose_envelope = dose_envelope
        self.dose_weighted = dose_weighted

        # The grid torch-ctf's own calculate_ctf_2d rebuilds on every call: ky
        # along the rows, angles from +kx towards +ky.
        freq = torch.fft.fftfreq(n_pixels, pixel_size)
        KY, KX = torch.meshgrid(freq, freq, indexing="ij")
        k2 = (KX**2 + KY**2).unsqueeze(0)
        self.register_buffer("k2", k2, persistent=False)
        self.register_buffer("k", torch.sqrt(k2), persistent=False)
        self.register_buffer(
            "theta", torch.atan2(KY, KX).unsqueeze(0), persistent=False
        )

        if bfactor is None:
            self.bfactor: torch.Tensor | None = None
        else:
            self.register_buffer(
                "bfactor", torch.as_tensor(bfactor, dtype=torch.float32).flatten()
            )

    def _resolve_amplitude_contrast(self, kwargs: dict) -> dict:
        """Enforce the specimen-absorption double-counting guard in place."""
        ac = kwargs["amplitude_contrast"]
        if self.specimen_absorption and torch.any(ac != 0):
            warnings.warn(
                "specimen_absorption=True but ctf_params.amplitude_contrast "
                "is nonzero -- amplitude contrast is assumed to already be "
                "baked into the exit wave via potential.apply_amplitude_contrast, "
                "so this term is being zeroed here to avoid double-counting "
                "it at both the specimen and lens stages. Pass "
                "specimen_absorption=False if that assumption is wrong for "
                "this run.",
                stacklevel=3,
            )
            kwargs = {**kwargs, "amplitude_contrast": torch.zeros_like(ac)}
        return kwargs

    def _zero_dc_for_nonlinear(self, transfer: torch.Tensor) -> torch.Tensor:
        """Pin the DC (k=0) transfer-function value to 1+0j for the nonlinear model.

        Every genuinely k-dependent chi term (defocus, astigmatism, Cs,
        trefoil, beam tilt, tetrafoil, ...) is already exactly zero at k=0
        by construction. The only terms that are *not* -- phase_shift and
        amplitude_contrast -- are both physically properties of the
        *scattered* wave relative to the unscattered reference beam, not of
        the reference beam itself (a real phase plate shifts the scattered
        beam relative to the central beam; amplitude contrast describes how
        the scattered signal alone splits into absorption/phase channels --
        neither has anything to say about the unscattered beam).

        In the nonlinear model the full complex wave is preserved, so any
        residual constant term left in chi at k=0 becomes a spatially
        uniform phase multiplying the *entire* real-space output (by the
        Fourier shift property) -- physically inert (no effect on intensity
        or on any interferometric/relative-phase quantity), so it must be
        removed for the phase-plate/amplitude-contrast terms to have their
        intended effect. This isn't optional or mode-tunable: it's the same
        DC-pinning aberrations.Aberration's phaseshift() already enforces
        for "nonlinear" (there, only phase_shift could ever be nonzero at
        DC; amplitude_contrast was unimplemented). "linear" mode does *not*
        get this treatment -- taking the real part downstream makes a
        uniform phase directly observable there, matching torch-ctf's own
        convention of never special-casing DC (see
        test_phase_shift_matches_old_aberration_ctf_model).
        """
        transfer = transfer.clone()
        transfer[..., 0, 0] = torch.ones(
            (), dtype=transfer.dtype, device=transfer.device
        )
        return transfer

    def _cuton_correction(self, kwargs: dict) -> torch.Tensor:
        """Undo the phase plate's shift below its cut-on.

        torch-ctf's phase is ``chi = aberration - deg2rad(phase_shift) - ...``
        and its transfer function ``exp(-i chi)``, so the plate contributes
        ``exp(+i deg2rad(phase_shift))`` at every frequency. Multiplying by
        ``exp(-i deg2rad(phase_shift) exp(-k^2 / (2 r^2)))`` leaves
        ``exp(+i deg2rad(phase_shift) (1 - exp(-k^2 / (2 r^2))))``.
        """
        assert self.phase_plate_cuton is not None
        shift = torch.deg2rad(torch.as_tensor(kwargs["phase_shift"]))
        shift = shift.to(device=self.k.device, dtype=self.k.dtype).reshape(-1, 1, 1)
        low_pass = torch.exp(-self.k2 / (2.0 * self.phase_plate_cuton**2))
        return torch.exp(-1j * shift * low_pass)

    def _phase(self, terms: dict) -> torch.Tensor:
        """The aberration phase ``chi``; the transfer function is ``exp(-i chi)``.

        torch-ctf's phase functions on this module's own grid. Its
        ``calculate_ctf_2d`` does the same, but rebuilds the grid on every
        call, holds more of the intermediate phases at once, changed the sign
        of the odd terms between 0.6 and 0.7, and in 0.6 takes the square root
        of the astigmatism, whose second derivative is wrong at zero.

        Odd terms carry the sign of 0.7 and RELION: a coefficient ``c`` of
        ``Z31`` or ``Z33`` multiplies the real CTF by ``exp(+i c k^3 ...)``, so
        it enters ``chi`` negated.

        Parameters
        ----------
        terms : dict
            From :meth:`CTFParameters.terms`.

        Returns
        -------
        torch.Tensor
            Radians, shape (B, Y, X), or (1, Y, X) if nothing varies per image.
        """
        # beam_tilt_mrad is one [bx, by] pair for every image, not per image.
        beam_tilt = terms["beam_tilt_mrad"]
        t = {k: _per_image(v) for k, v in terms.items() if k != "beam_tilt_mrad"}
        angle = 2 * (self.theta - torch.deg2rad(t["astigmatism_angle"]))
        chi = calculate_total_phase_shift(
            defocus_um=t["defocus"] + t["astigmatism"] * torch.cos(angle),
            voltage_kv=t["voltage"],
            spherical_aberration_mm=t["spherical_aberration"],
            phase_shift_degrees=t["phase_shift"],
            amplitude_contrast_fraction=t["amplitude_contrast"],
            fftfreq_grid_angstrom_squared=self.k2,
        )
        if t["even_zernike"]:
            chi = apply_even_zernikes(t["even_zernike"], chi, self.k, self.theta)
        if t["odd_zernike"] or beam_tilt is not None:
            chi = chi - apply_odd_zernikes(
                t["odd_zernike"],
                rho=self.k,
                theta=self.theta,
                voltage_kv=t["voltage"],
                spherical_aberration_mm=t["spherical_aberration"],
                beam_tilt_mrad=beam_tilt,
            )
        return chi

    def _laser_plate_factor(
        self, lpp_params: dict[str, float], voltage: torch.Tensor
    ) -> torch.Tensor:
        """The laser phase plate's factor on the transfer function.

        The laser advances the unscattered beam by ``eta(0)`` and a beam
        scattered to k by ``eta(k)``. Only the difference reaches the image,
        so the plate's phase shift is ``eta(0) - eta(k)``: zero at DC, and
        ``eta(0)`` away from the laser's focus, as for an ideal plate.

        ``torch_ctf.calc_LPP_ctf_2D`` is not used because, up to and including
        0.7.0, it puts ``eta(k)`` there instead, which gives contrast only to
        the frequencies the laser crosses (teamtomo/teamtomo#376).
        ``calc_LPP_phase`` returns ``eta`` and is unaffected.

        Parameters
        ----------
        lpp_params : dict[str, float]
            See :class:`CTFParameters`.
        voltage : torch.Tensor
            Accelerating voltage in kV, scalar or one per image.

        Returns
        -------
        torch.Tensor
            ``exp(i (eta(0) - eta(k)))``, broadcastable to (B, Y, X).
        """
        geometry = dict(lpp_params)
        dual_laser = geometry.pop("dual_laser", False)
        angles = [geometry.pop("laser_xy_angle_deg")]
        if dual_laser:
            angles.append(angles[0] + 90.0)

        # (ky, kx), ky along the rows: the order calc_LPP_phase measures the
        # laser's angle in, from +ky towards +kx.
        freq = torch.fft.fftfreq(self.n_pixels, self.pixel_size).to(self.k)
        grid = torch.stack(torch.meshgrid(freq, freq, indexing="ij"), dim=-1)
        voltage = _per_image(voltage)
        eta = torch.zeros_like(self.k)
        for angle in angles:
            eta = eta + calc_LPP_phase(
                fft_freq_grid=grid,
                laser_xy_angle_deg=angle,
                voltage=voltage,
                **geometry,
            )
        return torch.exp(1j * (eta[..., :1, :1] - eta))

    def transfer_function(
        self,
        ctf_params: CTFParameters,
        idx: torch.Tensor | slice | int | None = None,
        bfactor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the complex transfer function exp(-i*chi) for the given
        particle indices, with the constructor's B-factor or, without one,
        `bfactor`."""
        kwargs = ctf_params.terms(idx)
        kwargs = self._resolve_amplitude_contrast(kwargs)
        lpp_params = ctf_params.lpp_params
        resolve_phase_plate(self.phase_plate, self.phase_plate_cuton, lpp_params)
        transfer = torch.exp(-1j * self._phase(kwargs))

        if self.phase_plate_cuton is not None:
            transfer = transfer * self._cuton_correction(kwargs)
        if lpp_params is not None:
            transfer = transfer * self._laser_plate_factor(
                lpp_params, kwargs["voltage"]
            )

        if self.aberration_model == "nonlinear":
            transfer = self._zero_dc_for_nonlinear(transfer)

        if self.bfactor is not None:
            bfactor = self.bfactor
        if bfactor is not None:
            bfactor = bfactor.view(-1, 1, 1)
            if torch.any(bfactor != 0):
                transfer = transfer * b_envelope(self.k2, bfactor)

        # Cs/Cc/dose envelopes: aberrations._envelopes expects Å
        # throughout, but CTFParameters' defocus/spherical_aberration are
        # in torch-ctf's own units (micrometers/mm) -- converted here, at
        # the point of use, rather than changing CTFParameters' units.
        if self.convergence_angle is not None:
            cs_angstrom = (kwargs["spherical_aberration"] * 1e7).view(-1, 1, 1)
            # CTFParameters.defocus is already the (dfu + dfv) / 2 mean,
            # matching aberrations.Aberration's own defocus_avg.
            defocus_avg_angstrom = (kwargs["defocus"] * 1e4).view(-1, 1, 1)
            wavelength = energy_to_wavelength(kwargs["voltage"])
            transfer = transfer * cs_envelope(
                self.k,
                wavelength,
                cs_angstrom,
                defocus_avg_angstrom,
                self.convergence_angle,
            )

        if self.cc is not None:
            wavelength = energy_to_wavelength(kwargs["voltage"])
            voltage_v = kwargs["voltage"] * 1e3  # kV -> V (numerically eV-equivalent)
            transfer = transfer * cc_envelope(
                self.k2,
                wavelength,
                self.cc,
                voltage_v,
                self.energy_spread,
                self.deltaV_V,
                self.deltaI_I,
            )

        if self.dose_envelope and ctf_params.dose is not None:
            dose = ctf_params.dose.gather(idx).view(-1, 1, 1)
            pre = ctf_params.pre_exposure
            transfer = transfer * dose_envelope(
                self.k,
                dose,
                pre_exposure=0.0 if pre is None else pre.gather(idx).view(-1, 1, 1),
                weighted=self.dose_weighted,
                voltage=kwargs["voltage"],
            )

        return transfer

    def forward(
        self,
        exitwave: torch.Tensor,
        ctf_params: CTFParameters,
        idx: torch.Tensor | slice | int | None = None,
        bfactor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the transfer function to a complex exit wave.

        Parameters
        ----------
        exitwave : torch.Tensor
            Complex-valued exit wave, shape (B, Y, X).
        ctf_params : CTFParameters
            CTF parameters for this batch.
        idx : torch.Tensor | slice | int | None, optional
            Which particles' parameters to use. None selects all (assumes
            `ctf_params`'s per-particle fields already match `exitwave`'s
            batch order/size).
        bfactor : torch.Tensor, optional
            B-factor in Å^2, one value or one per image, used when the
            constructor was given none.

        Returns
        -------
        torch.Tensor
            Aberrated exit wave. Complex for ``"nonlinear"``, real for
            ``"linear"``.
        """
        transfer = self.transfer_function(ctf_params, idx=idx, bfactor=bfactor)
        aberrated = ifft2(fft2(exitwave) * transfer)
        if self.aberration_model != "linear":
            return aberrated
        if self.specimen_absorption:
            # No amplitude-contrast offset on either backend: the same
            # transfer function as aberrations.Aberration, same sign.
            return -torch.real(aberrated)
        # torch-ctf's complex CTF is exp(-i (chi - asin(amplitude_contrast))),
        # i times aberrations.Aberration's (offset by acos), so the weak-phase
        # contrast of a real projection is its NEGATED IMAGINARY part:
        # sqrt(1 - a^2) sin(chi) - a cos(chi) in specter's chi, which is
        # negative for underfocus -- the image every other model forms.
        return -torch.imag(aberrated)


def _per_image(value: Any) -> Any:
    """Shape a (B,) tensor (B, 1, 1), to broadcast against the grid; a dict's
    values likewise."""
    if isinstance(value, dict):
        return {name: _per_image(v) for name, v in value.items()}
    if value is None or value.dim() == 0:
        return value
    return value.view(-1, 1, 1)
