"""Compatibility bridge from specter's legacy, Å-based ctf_params
dict convention (``aberrations.Aberration``, ``imaging.CTF.params``)
to the new torch-ctf-backed :class:`~specter.ctf.CTFParameters`.

This exists so ``ExitWave.apply_ctf`` (and anything else holding a legacy
``ctf_params`` dict) can opt into the torch-ctf backend without every call
site needing to change: :class:`LegacyAberrationAdapter` has the exact same
call signature as ``aberrations.Aberration`` (``forward(exitwave,
ctf_params_dict)``), so the two are interchangeable wherever one is built
(``imaging._engines.aberration_engine``).

``lpp_params`` (laser phase plate) is deliberately *not* a ``ctf_params``
dict key, unlike every other term here: it's always a single shared
laser-instrument config, never per-particle, so it's a
:class:`LegacyAberrationAdapter` *construction-time* argument instead --
the same category as ``bfactor``/``convergence_angle``/``cc`` below, and a
natural match for its own separate section in a TOML config, rather than
being nested inside the per-particle CTF parameter dict.

Every unit conversion and Zernike-coefficient mapping here (dfu/dfv
Å -> defocus/astigmatism micrometers, cs Å -> mm, phaseshift
radians -> degrees, trefoil1/trefoil2 -> Z33c/Z33s, tiltx/tilty ->
Z31c/Z31s, tetrafoil1-4 -> Z42c/Z42s/Z44c/Z44s) is exactly what's
verified term-by-term against ``aberrations.Aberration`` in tests/test_ctf_transfer.py, including
against a real multi-particle CryoSPARC .cs file -- nothing new is
introduced here, this module only wires that already-validated conversion
into the legacy dict-based calling convention.

TODO (unit convention): the ``ctf_params`` dict handled here mirrors
CryoSPARC's own parameterization (dfu/dfv/cs in Å, tiltx/tilty/
phaseshift in radians, trefoil in Å³) -- it is not torch-ctf's
native convention (defocus in um, Cs in mm, angles in degrees,
Zernike coefficients in rad Å^n). Someone coming from RELION, or who already
has parameters in torch-ctf's own units, has no equally convenient entry
point today -- ``CTFParameters`` accepts native units directly, so
nothing is physically blocked, but there is no wrapper analogous to
``LegacyAberrationAdapter`` for that convention. Build one (or document
constructing ``CTFParameters`` directly) once a concrete RELION-style
consumer shows up.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .._defaults import DELTA_I_I, DELTA_V_V, ENERGY_SPREAD_EV
from ..aberrations import resolve_phase_plate
from ..constants import energy_to_wavelength
from ._parameters import CTFParameters
from ._transfer import TransferFunction
from specter.options import AberrationModel, PhasePlate


#: Keys this adapter maps. Declared so that a test can hold it equal to
#: `aberrations.Aberration`'s own term list: a term added there without a
#: mapping here then fails a test instead of being quietly ignored.
_SUPPORTED_CTF_PARAMS = frozenset(
    {
        "dfu",
        "dfv",
        "dfang",
        "cs",
        "phaseshift",
        "tiltx",
        "tilty",
        "trefoil1",
        "trefoil2",
        "tetrafoil1",
        "tetrafoil2",
        "tetrafoil3",
        "tetrafoil4",
        "dose",
    }
)


def ctf_params_dict_to_parameters(
    ctf_params: dict[str, Any],
    voltage: float,
    lpp_params: dict[str, float] | None = None,
    amplitude_contrast: float = 0.0,
) -> CTFParameters:
    """Convert a legacy Å/radian-based ``ctf_params`` dict (the
    ``aberrations.Aberration`` / ``imaging.CTF.params`` convention)
    into a :class:`CTFParameters`.

    Parameters
    ----------
    ctf_params : dict[str, Any]
        Any subset of ``{"dfu", "dfv", "dfang", "cs", "phaseshift",
        "tiltx", "tilty", "trefoil1", "trefoil2", "tetrafoil1" to
        "tetrafoil4", "dose", "pre_exposure"}``, matching
        exactly what ``imaging.CTF.params`` holds (and what
        ``aberrations.Aberration.transfer_function()`` accepts). Every key
        is optional -- an absent key means "no effect", the same as
        ``aberrations.Aberration``'s own ``ctf_params.get(key, self.zero)``
        fallback. ``"bfactor"`` is deliberately ignored here (see
        :class:`LegacyAberrationAdapter` -- it's a
        ``TransferFunction``-construction-time argument, not a per-call
        one, since in practice it's always the same constant value across
        every particle anyway).
    voltage : float
        Accelerating voltage in kV.
    lpp_params : dict[str, float], optional
        ``CTFParameters``-native-units laser-phase-plate dict (see
        ``CTFParameters``'s own ``lpp_params``  -- no unit conversion
        applied here, unlike every ``ctf_params`` dict key above), passed
        separately rather than as a ``ctf_params`` dict key since it's
        never per-particle. If set, takes precedence over
        ``ctf_params["phaseshift"]``: since ``torch_ctf.calc_LPP_ctf_2D``
        has no phase_shift argument at all, a physical laser phase plate
        replaces a uniform phase shift rather than combining with it, so
        ``"phaseshift"`` is dropped entirely whenever ``lpp_params`` is
        set (regardless of whether it's zero, absent, or a stale nonzero
        leftover in ``ctf_params``) rather than raising
        ``CTFParameters``'s own mutual-exclusivity error.
    amplitude_contrast : float, optional
        Amplitude contrast fraction, in [0, 1], passed straight through to
        ``CTFParameters``. Default 0.0 (see ``CTFParameters`` for why).

    Returns
    -------
    CTFParameters
    """
    dfu = ctf_params.get("dfu")
    dfv = ctf_params.get("dfv", dfu)
    dfang = ctf_params.get("dfang", 0.0)
    cs_angstrom = ctf_params.get("cs", 0.0)
    phaseshift_rad = ctf_params.get("phaseshift", 0.0)
    tiltx = ctf_params.get("tiltx", 0.0)
    tilty = ctf_params.get("tilty", 0.0)
    trefoil1 = ctf_params.get("trefoil1", 0.0)
    trefoil2 = ctf_params.get("trefoil2", 0.0)

    if dfu is None:
        # No defocus term at all -- e.g. ctf_params=None upstream. Matches
        # Aberration's own behaviour: the "dfu"/"dfv"/"dfang" branch is
        # skipped entirely, chi_defocus stays 0.
        defocus_um: float | torch.Tensor = 0.0
        astigmatism_um: float | torch.Tensor = 0.0
    else:
        defocus_um = (dfu + dfv) / 2 / 1e4
        astigmatism_um = (dfu - dfv) / 2 / 1e4

    # Zernike coefficients in rad Å^n, torch-ctf's convention. Its angle is
    # measured from kx and `aberrations._functions`' from ky, which is where
    # the signs and the sine/cosine exchange come from.
    odd_zernike: dict[str, float | torch.Tensor] = {}
    if _nonzero(trefoil1) or _nonzero(trefoil2):
        odd_zernike["Z33c"] = -torch.as_tensor(trefoil1)
        odd_zernike["Z33s"] = -torch.as_tensor(trefoil2)
    if _nonzero(tiltx) or _nonzero(tilty):
        wavelength = energy_to_wavelength(voltage)
        prefactor = 2 * math.pi * wavelength**2 * torch.as_tensor(cs_angstrom)
        odd_zernike["Z31c"] = -prefactor * torch.as_tensor(tiltx)
        odd_zernike["Z31s"] = -prefactor * torch.as_tensor(tilty)

    even_zernike: dict[str, float | torch.Tensor] = {}
    for key, name, sign in (
        ("tetrafoil1", "Z42c", -1.0),
        ("tetrafoil2", "Z42s", 1.0),
        ("tetrafoil3", "Z44c", 1.0),
        ("tetrafoil4", "Z44s", -1.0),
    ):
        value = ctf_params.get(key, 0.0)
        if _nonzero(value):
            even_zernike[name] = sign * torch.as_tensor(value)

    return CTFParameters(
        defocus=defocus_um,
        astigmatism=astigmatism_um,
        astigmatism_angle=dfang,
        voltage=voltage,
        spherical_aberration=torch.as_tensor(cs_angstrom) / 1e7,
        # lpp_params overwrites phase_shift -- a physical laser phase plate
        # replaces a uniform phase shift rather than combining with it (see
        # the "lpp_params" entry in this function's docstring).
        phase_shift=(
            0.0
            if lpp_params is not None
            else torch.rad2deg(torch.as_tensor(phaseshift_rad))
        ),
        even_zernike=even_zernike or None,
        odd_zernike=odd_zernike or None,
        lpp_params=lpp_params,
        dose=ctf_params.get("dose"),
        pre_exposure=ctf_params.get("pre_exposure"),
        amplitude_contrast=amplitude_contrast,
    )


def _nonzero(value: Any) -> bool:
    """True if `value` is anything but exactly zero (scalar or tensor)."""
    return bool(torch.any(torch.as_tensor(value) != 0))


class LegacyAberrationAdapter(nn.Module):
    """Drop-in replacement for ``aberrations.Aberration``, backed by
    :class:`TransferFunction`.

    Same call signature as ``Aberration`` (``forward(exitwave,
    ctf_params_dict)`` / ``__call__``), so any existing call site
    (``self.aberration(exitwave, ctf_batch)``) needs no changes -- only
    which class ``self.aberration`` is constructed from needs to change.
    Converts the legacy dict to :class:`CTFParameters` fresh on every
    call via :func:`ctf_params_dict_to_parameters`.

    Parameters
    ----------
    specimen_absorption : bool, optional
        Forwarded to :class:`TransferFunction` unchanged -- see its own
        docstring. Default True, matching ``aberrations.Aberration``'s
        default; a caller building this class directly for
        ``aberration_model="linear"`` (e.g. matching
        ``scattering_model="ctf"``) needs to pass False explicitly, the
        same way ``imaging._engines.aberration_engine`` does for the
        ``"legacy"`` backend.
    lpp_params : dict[str, float], optional
        Laser-phase-plate config, in ``CTFParameters``-native units. A
        construction-time argument, like ``bfactor``/``convergence_angle``/
        ``cc`` below, not a per-call ``ctf_params`` dict key -- it's always
        a single shared laser-instrument config, never per-particle. If
        set, overrides ``ctf_params["phaseshift"]`` on every call (see
        :func:`ctf_params_dict_to_parameters`).
    phase_plate : {"ideal", "volta", "laser"}, optional
        The phase-plate model, forwarded to :class:`TransferFunction`.
        ``"laser"`` requires ``lpp_params`` and the other two refuse them.
        None (default) infers ``"laser"`` from ``lpp_params`` and
        ``"ideal"`` without them, as before the option existed.
    phase_plate_cuton : float, optional
        The Volta cut-on in 1/Å, ``"volta"`` only. None takes 0.005, the
        default of Parakeet 0.4.7.

    References
    ----------
    .. [1] torch-ctf (v0.6.0): CTF functions for cryo-EM in torch. teamtomo.
       https://github.com/teamtomo/torch-ctf
    .. [2] Schwartz, O., Axelrod, J. J., Campbell, S. L., Turnbaugh, C., Glaeser,
       R. M., & Müller, H. (2019). Laser phase plate for transmission electron
       microscopy. *Nature Methods*, 16(10), 1016–1020.
       https://doi.org/10.1038/s41592-019-0552-2
    """

    def __init__(
        self,
        n_pixels: int,
        pixel_size: float,
        voltage: float,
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
        lpp_params: dict[str, float] | None = None,
        amplitude_contrast: float = 0.0,
        phase_plate: PhasePlate | None = None,
        phase_plate_cuton: float | None = None,
    ) -> None:
        super().__init__()
        phase_plate, phase_plate_cuton = resolve_phase_plate(
            phase_plate, phase_plate_cuton, lpp_params
        )
        self.amplitude_contrast = amplitude_contrast
        self.voltage = voltage
        self.lpp_params = lpp_params
        self.transfer_function_module = TransferFunction(
            n_pixels,
            pixel_size,
            aberration_model=aberration_model,
            specimen_absorption=specimen_absorption,
            bfactor=bfactor,
            convergence_angle=convergence_angle,
            cc=cc,
            energy_spread=energy_spread,
            deltaV_V=deltaV_V,
            deltaI_I=deltaI_I,
            dose_envelope=dose_envelope,
            dose_weighted=dose_weighted,
            phase_plate=phase_plate,
            phase_plate_cuton=phase_plate_cuton,
        )

    def forward(
        self, exitwave: torch.Tensor, ctf_params: dict[str, Any]
    ) -> torch.Tensor:
        params = ctf_params_dict_to_parameters(
            ctf_params,
            self.voltage,
            lpp_params=self.lpp_params,
            amplitude_contrast=self.amplitude_contrast,
        )
        return self.transfer_function_module(exitwave, params)
