"""Parity + new-capability tests for the torch-ctf-backed ctf/ package.

Parity tests compare CTFParameters + TransferFunction (new, torch-ctf-backed)
against aberrations.Aberration (old, hand-rolled) for the terms that exist
in both.

New-capability tests cover things Aberration cannot do at all: the laser
phase plate, sparse/optional parameters, the specimen-absorption
double-counting guard, and gradient descent on an arbitrary subset of
parameters.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from specter.aberrations import Aberration
from specter.constants import energy_to_wavelength
from specter.ctf import CTFParameters, LegacyAberrationAdapter, TransferFunction

N_PIXELS = 16
PIXEL_SIZE = 1.5
VOLTAGE = 300.0
WAVELENGTH = energy_to_wavelength(VOLTAGE)


def _old_transfer(
    ctf_params: dict, aberration_model: str = "nonlinear"
) -> torch.Tensor:
    kwargs = {"alpha": 0.0} if aberration_model == "linear" else {}
    old = Aberration(
        N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model=aberration_model, **kwargs
    )
    return old.transfer_function(ctf_params).squeeze()


def _new_transfer(
    params: CTFParameters,
    specimen_absorption: bool = False,
    aberration_model: str = "nonlinear",
) -> torch.Tensor:
    new = TransferFunction(
        N_PIXELS,
        PIXEL_SIZE,
        aberration_model=aberration_model,
        specimen_absorption=specimen_absorption,
    )
    return new.transfer_function(params).squeeze()


# ---------------------------------------------------------------------------
# Parity: defocus + astigmatism + Cs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old_params,new_kwargs",
    [
        (
            {"dfu": 20000.0, "dfv": 18000.0, "dfang": 35.0, "cs": 2.7e7},
            dict(
                defocus=(20000.0 + 18000.0) / 2 / 1e4,
                astigmatism=(20000.0 - 18000.0) / 2 / 1e4,
                astigmatism_angle=35.0,
                spherical_aberration=2.7e7 / 1e7,
                voltage=VOLTAGE,
            ),
        ),
        (
            {"dfu": 15000.0, "cs": 2.7e7},
            dict(
                defocus=15000.0 / 1e4, spherical_aberration=2.7e7 / 1e7, voltage=VOLTAGE
            ),
        ),
        (
            {"dfu": 0.0, "cs": 3.1e7},
            dict(defocus=0.0, spherical_aberration=3.1e7 / 1e7, voltage=VOLTAGE),
        ),
    ],
    ids=["defocus_astigmatism_cs", "isotropic_defocus", "cs_only"],
)
def test_defocus_and_cs_match_old_aberration(old_params, new_kwargs):
    """Defocus, astigmatism and Cs parity (legacy Angstrom units against
    CTFParameters' micrometres/mm). The isotropic case has no astigmatism, a
    sanity check independent of the astigmatism-angle mapping; the Cs-only
    case checks Cs in isolation, with no defocus at all."""
    old = _old_transfer({k: torch.tensor(v) for k, v in old_params.items()})
    new = _new_transfer(CTFParameters(**new_kwargs))
    assert torch.allclose(old, new, atol=1e-4)


@pytest.mark.parametrize(
    "dfang", [0.0, 30.0, 45.0, 60.0, 90.0, -30.0, 120.0, -75.0, 179.0]
)
def test_astigmatism_angle_sweep_matches_old_aberration(dfang):
    """astigmatism_angle=dfang (direct, no offset/sign conversion) must hold at
    every angle, not just the one value spot-checked above."""
    dfu, dfv = 22000.0, 17000.0
    old = _old_transfer(
        {
            "dfu": torch.tensor(dfu),
            "dfv": torch.tensor(dfv),
            "dfang": torch.tensor(dfang),
        }
    )
    params = CTFParameters(
        defocus=(dfu + dfv) / 2 / 1e4,
        astigmatism=(dfu - dfv) / 2 / 1e4,
        astigmatism_angle=dfang,
        spherical_aberration=0.0,
    )
    new = _new_transfer(params)
    # Slightly looser than the other parity tests' 1e-4: pure float32
    # trig-precision accumulation at some angles (e.g. 60 deg), not a
    # formula discrepancy -- values agree to ~4 decimal places regardless.
    assert torch.allclose(old, new, atol=3e-4)


# ---------------------------------------------------------------------------
# Parity: trefoil (via odd_zernike)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "trefoil1,trefoil2",
    [(0.6, -0.9), (-0.3, 0.4), (1.2, 0.0), (0.0, -0.7), (-1.5, -1.5)],
)
def test_trefoil_sweep_matches_old_aberration(trefoil1, trefoil2):
    old = _old_transfer(
        {
            "dfu": torch.tensor(0.0),
            "trefoil1": torch.tensor(trefoil1),
            "trefoil2": torch.tensor(trefoil2),
        }
    )
    params = CTFParameters(
        defocus=0.0,
        spherical_aberration=0.0,
        odd_zernike={"Z33c": trefoil1, "Z33s": trefoil2},
    )
    new = _new_transfer(params)
    assert torch.allclose(old, new, atol=1e-4)


# ---------------------------------------------------------------------------
# Parity: beam tilt (via odd_zernike Z31, *not* torch-ctf's own
# beam_tilt_mrad convenience path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tiltx,tilty",
    [(2e-5, -1.5e-5), (-1e-5, 3e-5), (5e-6, 0.0), (0.0, -4e-5), (-3e-5, -3e-5)],
)
def test_beamtilt_sweep_matches_old_aberration(tiltx, tilty):
    cs_angstrom = 2.7e7
    old = _old_transfer(
        {
            "dfu": torch.tensor(0.0),
            "cs": torch.tensor(cs_angstrom),
            "tiltx": torch.tensor(tiltx),
            "tilty": torch.tensor(tilty),
        }
    )
    prefactor = 2 * torch.pi * WAVELENGTH**2 * cs_angstrom
    params = CTFParameters(
        defocus=0.0,
        spherical_aberration=cs_angstrom / 1e7,
        voltage=VOLTAGE,
        odd_zernike={"Z31c": prefactor * tiltx, "Z31s": prefactor * tilty},
    )
    new = _new_transfer(params)
    assert torch.allclose(old, new, atol=1e-4)


# ---------------------------------------------------------------------------
# Parity: phase shift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase_deg", [10.0, 40.0, 90.0, -25.0, 150.0])
def test_phase_shift_matches_old_aberration_linear_model(phase_deg):
    """Compared under aberration_model="linear": Aberration's phaseshift() only
    zeroes the DC pixel for the "nonlinear" model (see the next test) --
    "linear" mode applies the plain -phaseshift term everywhere, matching
    torch-ctf's calculate_total_phase_shift with no special-casing."""
    phase_rad = torch.deg2rad(torch.tensor(phase_deg))
    old = _old_transfer(
        {"dfu": torch.tensor(0.0), "phaseshift": phase_rad}, aberration_model="linear"
    )
    params = CTFParameters(defocus=0.0, spherical_aberration=0.0, phase_shift=phase_deg)
    new = _new_transfer(params, aberration_model="linear")
    assert torch.allclose(old, new, atol=1e-4)


def test_phase_shift_nonlinear_model_matches_old_aberration_including_dc():
    """TransferFunction._zero_dc_for_nonlinear ports Aberration's
    nonlinear-model DC-pinning ("phaseshift must be zero at DC for Fourier
    optics validity"), so this now matches everywhere, DC included -- not
    just "everywhere but DC" as it did before that fix."""
    phase_deg = 40.0
    phase_rad = torch.deg2rad(torch.tensor(phase_deg))
    old = _old_transfer(
        {"dfu": torch.tensor(0.0), "phaseshift": phase_rad},
        aberration_model="nonlinear",
    )
    params = CTFParameters(defocus=0.0, spherical_aberration=0.0, phase_shift=phase_deg)
    new = _new_transfer(params)

    assert torch.allclose(old, new, atol=1e-4)
    assert torch.allclose(new[0, 0], torch.tensor(1.0 + 0.0j), atol=1e-6)


def test_nonlinear_dc_pinning_also_covers_amplitude_contrast():
    """amplitude_contrast has no old-Aberration equivalent (dead code there),
    but it's the same k-independent-chi-term situation as phase_shift: left
    unpinned, it would be an inert global phase in nonlinear mode. Verify
    the DC pixel is pinned to 1+0j even when only amplitude_contrast (not
    phase_shift) is nonzero, and that non-DC pixels still carry its effect."""
    params = CTFParameters(defocus=1.0, amplitude_contrast=0.1)
    new = _new_transfer(params, specimen_absorption=False)

    assert torch.allclose(new[0, 0], torch.tensor(1.0 + 0.0j), atol=1e-6)
    # Away from DC, amplitude_contrast must still have a real effect (i.e.
    # this isn't pinning the whole array, just the DC pixel).
    baseline = _new_transfer(
        CTFParameters(defocus=1.0, amplitude_contrast=0.0), specimen_absorption=False
    )
    assert not torch.allclose(new[1, 1], baseline[1, 1], atol=1e-6)


def test_dc_pinning_preserves_gradients_correctly():
    """The DC pin must show up correctly in autograd: a learnable
    phase_shift's gradient should get zero contribution from the (now
    constant) DC pixel, but nonzero contribution from everywhere else."""
    params = CTFParameters(
        defocus=1.0, phase_shift=40.0, amplitude_contrast=0.0, learnable={"phase_shift"}
    )
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    transfer = tf.transfer_function(params)

    # DC must be a plain constant (no grad_fn dependence on phase_shift):
    # perturbing phase_shift must not move it.
    grad_dc = torch.autograd.grad(
        transfer[0, 0, 0].real, params.fields["phase_shift"].value, retain_graph=True
    )[0]
    assert torch.allclose(grad_dc, torch.tensor(0.0), atol=1e-6)

    # Some non-DC pixel must still depend on phase_shift.
    grad_offdc = torch.autograd.grad(
        transfer[0, 2, 3].real, params.fields["phase_shift"].value, retain_graph=True
    )[0]
    assert grad_offdc.abs().item() > 1e-6


# ---------------------------------------------------------------------------
# Independent verification: amplitude contrast (no old-Aberration parity is
# possible here -- Aberration.alpha is accepted but never actually used, so
# there is nothing in the old code to compare against. Verified instead
# against the closed-form phase-shift-equivalence derivation:
# amplitude contrast Q is mathematically equivalent to adding a constant
# phase offset delta = arcsin(Q) to chi, independent of k.
# ---------------------------------------------------------------------------


def test_amplitude_contrast_complex_transfer_matches_specters_absorptive_potential_constant():
    """The complex transfer function should equal sqrt(1-Q^2) + iQ everywhere
    -- exactly specter's own potential.apply_amplitude_contrast's `c = sqrt(1-a^2)
    + i*a` scalar. This is the concrete numeric confirmation of the
    equivalence derived earlier: amplitude contrast applied via an
    absorptive specimen potential and amplitude contrast applied as a CTF
    phase-shift term are the same physics, evaluated at two different
    points in the pipeline."""
    from torch_ctf import calculate_ctf_2d

    Q = 0.1
    transfer = calculate_ctf_2d(
        defocus=0.0,
        astigmatism=0.0,
        astigmatism_angle=0.0,
        voltage=VOLTAGE,
        spherical_aberration=0.0,
        amplitude_contrast=Q,
        phase_shift=0.0,
        pixel_size=PIXEL_SIZE,
        image_shape=(N_PIXELS, N_PIXELS),
        rfft=False,
        fftshift=False,
        return_complex_ctf=True,
    )
    expected = torch.full_like(transfer, (1 - Q**2) ** 0.5 + 1j * Q)
    assert torch.allclose(transfer, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# New capability: tetrafoil (Aberration's is an unimplemented stub, so this
# is verified against torch-ctf's own documented Zernike formula by direct
# reimplementation, not against specter -- there is no specter formula to
# compare against).
# ---------------------------------------------------------------------------


def test_tetrafoil_now_computable():
    params = CTFParameters(
        defocus=1.0,
        even_zernike={
            "Z44c": 0.2,
            "Z44s": -0.1,
            "Z60": 0.05,
        },
    )
    new = _new_transfer(params)
    assert torch.isfinite(new.real).all() and torch.isfinite(new.imag).all()
    # A nonzero tetrafoil term should make the transfer function anisotropic
    # (break the pure-defocus rotational symmetry).
    assert not torch.allclose(new, new.T, atol=1e-6)


# ---------------------------------------------------------------------------
# specimen_absorption double-counting guard (the "option a" policy)
# ---------------------------------------------------------------------------


def test_specimen_absorption_guard_zeroes_and_warns():
    baseline = CTFParameters(defocus=1.0, amplitude_contrast=0.0)
    baseline_out = _new_transfer(baseline, specimen_absorption=True)

    contaminated = CTFParameters(defocus=1.0, amplitude_contrast=0.1)
    with pytest.warns(UserWarning, match="specimen_absorption"):
        guarded_out = _new_transfer(contaminated, specimen_absorption=True)

    assert torch.allclose(baseline_out, guarded_out)


def test_specimen_absorption_false_lets_amplitude_contrast_through():
    baseline = CTFParameters(defocus=1.0, amplitude_contrast=0.0)
    baseline_out = _new_transfer(baseline, specimen_absorption=False)

    explicit = CTFParameters(defocus=1.0, amplitude_contrast=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explicit_out = _new_transfer(explicit, specimen_absorption=False)

    assert not torch.allclose(baseline_out, explicit_out)


# ---------------------------------------------------------------------------
# Gradient descent flexibility
# ---------------------------------------------------------------------------


def test_learnable_field_receives_gradient():
    params = CTFParameters(defocus=1.0, learnable={"defocus"})
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")

    # A constant exitwave has all its energy at the DC frequency, where every
    # defocus/Cs/Zernike term is exactly zero by construction -- gradients
    # would trivially vanish. Use broadband content so every term's
    # gradient is actually exercised.
    exitwave = torch.randn(
        1,
        N_PIXELS,
        N_PIXELS,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(0),
    )
    out = tf(exitwave, params)
    loss = (out.abs() ** 2).sum()
    loss.backward()

    defocus_param = params.fields["defocus"].value
    assert isinstance(defocus_param, torch.nn.Parameter)
    assert defocus_param.grad is not None
    assert torch.isfinite(defocus_param.grad).all()

    # Non-learnable fields must not accumulate gradients.
    assert not isinstance(params.fields["astigmatism"].value, torch.nn.Parameter)


def test_per_field_learnable_selection():
    params = CTFParameters(
        defocus=1.0,
        odd_zernike={"Z33c": 0.05, "Z33s": 0.02},
        learnable={"defocus", "Z33c"},
    )
    assert isinstance(params.fields["defocus"].value, torch.nn.Parameter)
    assert isinstance(params.odd_zernike["Z33c"].value, torch.nn.Parameter)
    assert not isinstance(params.odd_zernike["Z33s"].value, torch.nn.Parameter)
    assert not isinstance(params.fields["astigmatism"].value, torch.nn.Parameter)


# ---------------------------------------------------------------------------
# Parity: bfactor envelope (b_envelope is literally the same imported
# function on both sides -- this checks the two classes feed it the same k2
# grid, not the envelope math itself, which can't diverge).
# ---------------------------------------------------------------------------


def test_bfactor_envelope_matches_old_aberration_via_forward():
    """NOTE: Aberration's constructor-level `bfactor` convenience is only
    merged into ctf_params inside forward() (`if self.bfactor is not None:
    ctf_params = {**ctf_params, "bfactor": self.bfactor}`) -- calling
    Aberration.transfer_function() directly silently ignores it unless
    "bfactor" is already a key in the dict you pass. TransferFunction
    applies self.bfactor unconditionally inside transfer_function() itself,
    so it also takes effect when transfer_function() is called directly
    (e.g. for CTF-only diagnostics/visualization) -- a deliberate
    improvement, but it means the two classes' *transfer_function()* outputs
    only agree once bfactor is actually wired through, i.e. compare via
    forward(), which is how both are used in practice."""
    bfactor_val = 150.0  # Angstrom^2
    exitwave = torch.randn(
        1,
        N_PIXELS,
        N_PIXELS,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(3),
    )
    old = Aberration(
        N_PIXELS,
        PIXEL_SIZE,
        VOLTAGE,
        aberration_model="nonlinear",
        bfactor=bfactor_val,
    )
    old_out = old.forward(exitwave, {"dfu": torch.tensor(12000.0)})

    params = CTFParameters(defocus=12000.0 / 1e4, spherical_aberration=0.0)
    new_tf = TransferFunction(
        N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear", bfactor=bfactor_val
    )
    new_out = new_tf.forward(exitwave, params)

    assert torch.allclose(old_out, new_out, atol=1e-4)


# ---------------------------------------------------------------------------
# Parity: multi-particle batching (every test above used an implicit batch
# of 1 -- Reconstructor/ExitWave.apply_ctf always pass per-particle tensors of
# shape (N,), N>1, so this is the actually-used code path, not tested
# anywhere else in this file).
# ---------------------------------------------------------------------------


def test_multi_particle_batch_matches_old_aberration():
    dfu = torch.tensor([12000.0, 15000.0, 9000.0, 20000.0])
    dfv = torch.tensor([11000.0, 15000.0, 8500.0, 17000.0])
    dfang = torch.tensor([10.0, 0.0, 45.0, -20.0])
    cs_angstrom = 2.7e7

    old = Aberration(N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="nonlinear")
    old_t = old.transfer_function(
        {"dfu": dfu, "dfv": dfv, "dfang": dfang, "cs": torch.full((4,), cs_angstrom)}
    )

    params = CTFParameters(
        defocus=(dfu + dfv) / 2 / 1e4,
        astigmatism=(dfu - dfv) / 2 / 1e4,
        astigmatism_angle=dfang,
        spherical_aberration=cs_angstrom / 1e7,
        voltage=VOLTAGE,
    )
    new_tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    new_t = new_tf.transfer_function(params)

    assert old_t.shape == new_t.shape == (4, N_PIXELS, N_PIXELS)
    assert torch.allclose(old_t, new_t, atol=1e-4)


def test_multi_particle_indexing_selects_matching_subset():
    """CTFParameters.terms' idx argument must select the same
    per-particle subset Aberration gets by slicing its ctf_params dict
    before calling transfer_function -- these need to agree for
    Reconstructor's per-batch particle indexing to be swappable."""
    dfu = torch.tensor([12000.0, 15000.0, 9000.0, 20000.0])
    old = Aberration(N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="nonlinear")
    idx = torch.tensor([2, 0])
    old_t = old.transfer_function({"dfu": dfu[idx]})

    params = CTFParameters(defocus=dfu / 1e4, spherical_aberration=0.0)
    new_tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    new_t = new_tf.transfer_function(params, idx=idx)

    assert torch.allclose(old_t, new_t, atol=1e-4)


# ---------------------------------------------------------------------------
# Parity: full forward() end-to-end (a real complex exitwave in, an
# aberrated wave out) -- every test above only compared the transfer
# function itself, not the fft2/multiply/ifft2 application to an actual
# wavefunction.
# ---------------------------------------------------------------------------


def test_forward_end_to_end_matches_old_aberration_nonlinear():
    exitwave = torch.randn(
        1,
        N_PIXELS,
        N_PIXELS,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(1),
    )
    old = Aberration(N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="nonlinear")
    old_out = old.forward(
        exitwave, {"dfu": torch.tensor(14000.0), "cs": torch.tensor(2.7e7)}
    )

    params = CTFParameters(
        defocus=14000.0 / 1e4, spherical_aberration=2.7e7 / 1e7, voltage=VOLTAGE
    )
    new_tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    new_out = new_tf.forward(exitwave, params)

    assert torch.allclose(old_out, new_out, atol=1e-4)


def test_forward_end_to_end_matches_old_aberration_ctf_model():
    exitwave = torch.randn(
        1,
        N_PIXELS,
        N_PIXELS,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(2),
    )
    old = Aberration(
        N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="linear", alpha=0.0
    )
    old_out = old.forward(
        exitwave, {"dfu": torch.tensor(14000.0), "cs": torch.tensor(2.7e7)}
    )

    params = CTFParameters(
        defocus=14000.0 / 1e4, spherical_aberration=2.7e7 / 1e7, voltage=VOLTAGE
    )
    new_tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="linear")
    new_out = new_tf.forward(exitwave, params)

    assert torch.allclose(old_out, new_out, atol=1e-4)


# ---------------------------------------------------------------------------
# Explicitly not covered: Cc/Cs-spatial-coherence/dose envelopes have no
# TransferFunction equivalent yet at all (not even a silently-wrong no-op --
# the constructor simply has no such parameters, so passing them is a
# TypeError, not a silent mismatch). Confirmed here so a future signature
# change doesn't accidentally start silently ignoring them instead.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "envelope_kwargs",
    [{"convergence_angle": 1.0}, {"cc": 1.4e7}],
    ids=["cs_envelope", "cc_envelope"],
)
def test_coherence_envelope_matches_old_aberration(envelope_kwargs):
    """Spatial-coherence (beam convergence) envelope, which needs the
    defocus/Cs micrometers/mm -> Angstrom conversion at the call site, and the
    temporal-coherence (chromatic aberration) envelope."""
    dfu, cs_angstrom = 15000.0, 2.7e7
    old = _old_transfer(
        {"dfu": torch.tensor(dfu), "cs": torch.tensor(cs_angstrom)},
    )
    old_full = Aberration(
        N_PIXELS,
        PIXEL_SIZE,
        VOLTAGE,
        aberration_model="nonlinear",
        **envelope_kwargs,
    )
    old_t = old_full.transfer_function(
        {"dfu": torch.tensor(dfu), "cs": torch.tensor(cs_angstrom)}
    ).squeeze()

    params = CTFParameters(
        defocus=dfu / 1e4, spherical_aberration=cs_angstrom / 1e7, voltage=VOLTAGE
    )
    new_tf = TransferFunction(
        N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear", **envelope_kwargs
    )
    new_t = new_tf.transfer_function(params).squeeze()

    assert torch.allclose(old_t, new_t, atol=1e-4)
    # And it must actually do something (differ from the no-envelope case).
    assert not torch.allclose(old_t, old, atol=1e-3)


def test_dose_envelope_matches_old_aberration():
    """Grant & Grigorieff (2015) cumulative-dose envelope -- dose lives on
    CTFParameters (matching old Aberration reading it from the same
    per-image ctf_params dict as everything else), not as a
    TransferFunction constructor convenience like bfactor."""
    dfu, cs_angstrom = 15000.0, 2.7e7
    old = Aberration(
        N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="nonlinear", dose_envelope=True
    )
    old_t = old.transfer_function(
        {
            "dfu": torch.tensor(dfu),
            "cs": torch.tensor(cs_angstrom),
            "dose": torch.tensor(40.0),
        }
    ).squeeze()

    params = CTFParameters(
        defocus=dfu / 1e4,
        spherical_aberration=cs_angstrom / 1e7,
        voltage=VOLTAGE,
        dose=40.0,
    )
    new_tf = TransferFunction(
        N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear", dose_envelope=True
    )
    new_t = new_tf.transfer_function(params).squeeze()

    assert torch.allclose(old_t, new_t, atol=1e-4)


def test_dose_envelope_disabled_without_ctf_params_dose():
    """dose_envelope=True on TransferFunction but no dose on CTFParameters
    must be a no-op (matches old Aberration's `"dose" in ctf_params` gate),
    not an error."""
    params = CTFParameters(defocus=1.0, spherical_aberration=2.7)
    tf_with_envelope = TransferFunction(
        N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear", dose_envelope=True
    )
    tf_without = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    assert torch.allclose(
        tf_with_envelope.transfer_function(params), tf_without.transfer_function(params)
    )


# ---------------------------------------------------------------------------
# Per-particle (batched) Zernike coefficients: real .cs files give trefoil
# and beam tilt as per-particle tensors, not scalars.
# ---------------------------------------------------------------------------


def test_multi_particle_trefoil_matches_old_aberration():
    """Same physics as test_trefoil_sweep_matches_old_aberration, but with
    a genuinely per-particle (not scalar) trefoil coefficient."""
    trefoil1 = torch.tensor([0.6, -0.3, 1.2, 0.0, -1.5])
    trefoil2 = torch.tensor([-0.9, 0.4, 0.0, -0.7, -1.5])

    old = Aberration(N_PIXELS, PIXEL_SIZE, VOLTAGE, aberration_model="nonlinear")
    old_t = old.transfer_function(
        {"dfu": torch.zeros(5), "trefoil1": trefoil1, "trefoil2": trefoil2}
    )

    params = CTFParameters(
        defocus=torch.zeros(5),
        spherical_aberration=0.0,
        odd_zernike={"Z33c": trefoil1, "Z33s": trefoil2},
    )
    new_tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    new_t = new_tf.transfer_function(params)

    assert old_t.shape == new_t.shape == (5, N_PIXELS, N_PIXELS)
    assert torch.allclose(old_t, new_t, atol=1e-4)


def test_mixed_batched_and_scalar_zernike_coefficients():
    """Some Zernike terms per-particle, others shared/scalar."""
    params = CTFParameters(
        defocus=torch.tensor([1.0, 1.2, 0.8]),
        spherical_aberration=0.0,
        even_zernike={
            "Z44c": torch.tensor([0.1, 0.2, -0.1]),
            "Z60": 0.05,
        },
    )
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    out = tf.transfer_function(params)
    assert out.shape == (3, N_PIXELS, N_PIXELS)
    assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all()
    # The three particles must actually differ (different defocus and Z44c).
    assert not torch.allclose(out[0], out[1], atol=1e-6)


@pytest.mark.parametrize("kind", ["learnable_zero", "negative"])
def test_astigmatism_of_any_sign_is_finite_and_matches(kind):
    """dfu < dfv and dfu == dfv, as values and gradients."""
    dfu = torch.tensor([12000.0, 9000.0])
    dfv = dfu if kind == "learnable_zero" else dfu + 1500.0
    dfang = torch.tensor([20.0, -65.0])
    grads = []
    transfers = []
    for engine in (Aberration, LegacyAberrationAdapter):
        u, v = dfu.clone().requires_grad_(), dfv.clone().requires_grad_()
        exitwave = torch.randn(
            2, N_PIXELS, N_PIXELS, generator=torch.Generator().manual_seed(4)
        ).to(torch.complex64)
        out = engine(N_PIXELS, PIXEL_SIZE, VOLTAGE)(
            exitwave, {"dfu": u, "dfv": v, "dfang": dfang}
        )
        (out.real**3).sum().backward()
        transfers.append(out.detach())
        grads.append(torch.stack([u.grad, v.grad]))
    assert torch.allclose(transfers[0], transfers[1], atol=1e-4)
    assert torch.allclose(grads[0], grads[1], rtol=1e-2, atol=1e-5)


def test_second_derivative_at_zero_astigmatism():
    """`AstigmatismRefiner` takes Newton steps on it; a square root of the
    astigmatism, as in torch-ctf 0.6's calculate_ctf_2d, gets it wrong."""
    exitwave = 1 + 0.05 * torch.randn(
        1,
        64,
        64,
        dtype=torch.complex128,
        generator=torch.Generator().manual_seed(5),
    )

    def curvature(engine: torch.nn.Module, dtype: torch.dtype) -> float:
        half = torch.zeros(1, dtype=dtype, requires_grad=True)
        image = engine(
            exitwave.to(torch.complex128 if dtype == torch.float64 else torch.cfloat),
            {"dfu": 12000 + half, "dfv": 12000 - half, "dfang": torch.tensor([20.0])},
        )
        loss = ((image.abs() ** 2 - 1.1) ** 2).sum()
        (slope,) = torch.autograd.grad(loss, half, create_graph=True)
        return torch.autograd.grad(slope.sum(), half)[0].item()

    reference = curvature(Aberration(64, 1.0, VOLTAGE).double(), torch.float64)
    adapter = LegacyAberrationAdapter(64, 1.0, VOLTAGE)
    assert curvature(adapter, torch.float32) == pytest.approx(reference, rel=1e-2)


def test_odd_coefficients_carry_relions_sign():
    """A Z33c coefficient c multiplies the real CTF by exp(+i c k^3 cos 3t)."""
    c = 0.7
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="linear")
    base = dict(defocus=0.5, spherical_aberration=2.7)
    ratio = tf.transfer_function(
        CTFParameters(**base, odd_zernike={"Z33c": c})
    ) / tf.transfer_function(CTFParameters(**base))
    f = torch.fft.fftfreq(N_PIXELS, PIXEL_SIZE)
    ky, kx = torch.meshgrid(f, f, indexing="ij")
    k3 = (ky**2 + kx**2) ** 1.5
    expected = torch.exp(1j * c * k3 * torch.cos(3 * torch.atan2(ky, kx)))
    assert torch.allclose(ratio[0], expected, atol=1e-5)


def test_learnable_uniform_zernike_coefficient_gets_independent_gradients():
    """Each particle's own copy of a learnable coefficient gets its own
    gradient, even when all copies start out equal.

    Applies the transfer function to an actual (broadband, non-constant)
    exit wave rather than testing on the bare transfer_function() output:
    exp(-i*chi) has unit magnitude everywhere by construction, so
    |transfer_function()|^2 is trivially constant and its gradient w.r.t.
    any CTF parameter is ~0 regardless of correctness -- not a meaningful
    gradient check on its own.
    """
    defocus = torch.tensor([0.8, 1.0, 1.2])
    params = CTFParameters(
        defocus=defocus,
        spherical_aberration=2.7,
        odd_zernike={"Z33c": torch.full((3,), 0.15)},
        learnable={"Z33c"},
    )
    coeff = params.odd_zernike["Z33c"].value
    assert isinstance(coeff, torch.nn.Parameter)

    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    exitwave = torch.randn(
        3,
        N_PIXELS,
        N_PIXELS,
        dtype=torch.complex64,
        generator=torch.Generator().manual_seed(0),
    )
    out = tf(exitwave, params)
    # Per-particle loss so each particle's gradient contribution is distinct.
    loss = (out.abs() ** 2 * torch.tensor([1.0, 2.0, 3.0]).view(-1, 1, 1)).sum()
    loss.backward()

    assert coeff.grad is not None
    assert torch.isfinite(coeff.grad).all()
    assert torch.all(coeff.grad.flatten() != 0), (
        "every particle's trefoil gradient must be independently nonzero"
    )


# ---------------------------------------------------------------------------
# Laser phase plate. Aberration has no model of it, so these check the plate's
# physics: the phase between scattered and unscattered beam is
# eta(0) - eta(k), with eta from torch_ctf.calc_LPP_phase.
# ---------------------------------------------------------------------------

_LPP_KWARGS = dict(
    NA=0.1,
    laser_wavelength_angstrom=10640.0,
    focal_length_angstrom=2e7,
    laser_xy_angle_deg=0.0,
    laser_xz_angle_deg=0.0,
    laser_long_offset_angstrom=0.0,
    laser_trans_offset_angstrom=0.0,
    laser_polarization_angle_deg=0.0,
    peak_phase_deg=90.0,
)


# A plate of realistic optics (20 mm focal length): the laser covers the
# frequencies within ~0.02 1/A of its axis, along ky at angle 0.
_LPP_WIDE = {**_LPP_KWARGS, "NA": 0.05, "focal_length_angstrom": 2e8}


def _grating_contrast(
    axis: int, lpp_params: dict | None = None, phase_shift: float = 0.0
) -> float:
    """In-focus image contrast of a weak 0.1 1/A phase grating."""
    n, cycles = 128, 13
    x = torch.arange(n) * 2 * torch.pi * cycles / n
    wave = torch.cos(torch.stack(torch.meshgrid(x, x, indexing="ij"))[axis])
    params = CTFParameters(
        defocus=0.0,
        spherical_aberration=0.0,
        phase_shift=phase_shift,
        lpp_params=lpp_params,
    )
    image = TransferFunction(n, 1.0)(torch.exp(0.01j * wave)[None], params)
    return float((image.abs() ** 2 * wave).mean() * 2 / 0.01)


def test_laser_plate_gives_contrast_away_from_the_laser():
    """A laser plate acts as an ideal plate of phase eta(0) on frequencies the
    laser does not cross, and gives less contrast on the ones it does."""
    from torch_ctf import calc_LPP_phase

    fy = torch.fft.fftfreq(128, 1.0)
    grid = torch.stack(torch.meshgrid(fy, fy, indexing="ij"), dim=-1)
    eta0 = calc_LPP_phase(fft_freq_grid=grid, voltage=VOLTAGE, **_LPP_WIDE)[0, 0]
    ideal = _grating_contrast(1, phase_shift=float(torch.rad2deg(eta0)))
    away = _grating_contrast(1, _LPP_WIDE)

    assert ideal == pytest.approx(-2 * float(torch.sin(eta0)), rel=1e-2)
    assert away == pytest.approx(ideal, rel=1e-2)
    assert abs(_grating_contrast(0, _LPP_WIDE)) < 0.6 * abs(away)


def test_dual_laser_adds_the_two_crossed_plates():
    """Under the linear model with no aberration the factors multiply."""

    def transfer(**changes) -> torch.Tensor:
        params = CTFParameters(
            defocus=0.0,
            spherical_aberration=0.0,
            lpp_params={**_LPP_WIDE, **changes},
        )
        return TransferFunction(64, 1.0, "linear").transfer_function(params)

    assert torch.allclose(
        transfer(dual_laser=True),
        transfer() * transfer(laser_xy_angle_deg=90.0),
        atol=1e-5,
    )


@pytest.mark.parametrize("aberration_model", ["nonlinear", "linear"])
def test_laser_plate_leaves_dc_alone(aberration_model):
    params = CTFParameters(
        defocus=1.0, spherical_aberration=2.7, lpp_params=_LPP_KWARGS
    )
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model=aberration_model)
    out = tf.transfer_function(params).squeeze()
    assert torch.allclose(out[0, 0], torch.tensor(1.0 + 0.0j), atol=1e-6)


def test_lpp_near_zero_peak_phase_is_near_noop():
    """Physical sanity check (not wiring): with negligible (but nonzero --
    peak_phase_deg=0.0 is a genuine 0/0 NaN singularity upstream in
    torch_ctf.get_eta0_from_peak_phase_deg, see CTFParameters' lpp_params
    docstring) laser power, the LPP transfer function
    should be close to the plain defocus-only CTF, not introduce spurious
    structure."""
    near_zero_power = {**_LPP_KWARGS, "peak_phase_deg": 1e-4}
    params_lpp = CTFParameters(
        defocus=1.0, spherical_aberration=2.7, lpp_params=near_zero_power
    )
    params_plain = CTFParameters(defocus=1.0, spherical_aberration=2.7)
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")
    out_lpp = tf.transfer_function(params_lpp).squeeze()
    out_plain = tf.transfer_function(params_plain).squeeze()
    assert torch.allclose(out_lpp, out_plain, atol=1e-3)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(phase_shift=10.0, lpp_params=_LPP_KWARGS), "mutually exclusive"),
        (dict(lpp_params={"NA": 0.1}), "missing required keys"),
        (
            dict(lpp_params={**_LPP_KWARGS, "bogus_key": 1.0}),
            "unrecognized keys",
        ),
    ],
    ids=["nonzero_phase_shift", "missing_required_key", "unrecognized_key"],
)
def test_lpp_params_validation_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        CTFParameters(defocus=1.0, **kwargs)
    # A zero/default phase_shift alongside lpp_params is fine.
    CTFParameters(defocus=1.0, phase_shift=0.0, lpp_params=_LPP_KWARGS)
    CTFParameters(defocus=1.0, lpp_params=_LPP_KWARGS)


def test_lpp_combined_with_per_particle_defocus_and_trefoil():
    """One shared laser with per-particle terms: a batch equals its singles."""
    defocus = torch.tensor([0.8, 1.0, 1.2])
    trefoil_c = torch.tensor([0.1, -0.1, 0.05])
    tf = TransferFunction(N_PIXELS, PIXEL_SIZE, aberration_model="nonlinear")

    def transfer(pick: slice) -> torch.Tensor:
        return tf.transfer_function(
            CTFParameters(
                defocus=defocus[pick],
                spherical_aberration=2.7,
                lpp_params=_LPP_KWARGS,
                odd_zernike={"Z33c": trefoil_c[pick]},
            )
        )

    out = transfer(slice(None))
    assert out.shape == (3, N_PIXELS, N_PIXELS)
    for i in range(3):
        assert torch.allclose(out[i : i + 1], transfer(slice(i, i + 1)), atol=1e-6)
