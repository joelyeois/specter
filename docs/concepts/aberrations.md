# Aberrations

The second stage of [forward simulation](forward-simulation.md) applies
the microscope's optical transfer function to the exit wave produced by
[scattering](scattering/index.md): defocus, spherical aberration,
astigmatism, higher-order aberration terms, and the envelope functions
that set a practical information limit. `Aberration` builds the total
wavefront aberration phase \(\chi(k)\) term by term from a per-image
`ctf_params` dict, following the conventions of Kirkland (2010) and
Penczek (2010).

!!! example "In code"
    This page is the theory behind [Contrast transfer function](../walkthrough/ctf.md) and [Partial coherence](../walkthrough/coherence.md), which show it step by step with code and figures.

!!! info "Source"
    `specter.aberrations._functions` (per-term \(\chi(k)\) contributions),
    `_aberration.Aberration` (composes them into a transfer function), and
    `_envelopes` (the multiplicative amplitude envelopes). The opt-in
    `torch_ctf` backend covered below lives in `specter.ctf`
    (`_legacy.LegacyAberrationAdapter`, `_parameters.CTFParameters`,
    `_transfer.TransferFunction`). Figures are produced by
    `docs-figures/aberrations.py`, which calls `Aberration.transfer_function`
    and the `_envelopes` functions directly.

## The transfer function

`Aberration` applies a single complex-valued transfer function in Fourier
space,

\[
\psi_{\mathrm{aberrated}} = \mathcal{F}^{-1}\!\big[\mathcal{F}[\psi]\cdot T(k)\big],
\qquad
T(k) = \exp(-i\chi(k))
\]

where \(\chi(k)\) is the sum of the terms whose keys appear in the
`ctf_params` dict passed to `forward()`. A term whose key is absent
contributes nothing and is not evaluated. Every term below is a pure function
of a frequency-grid tensor and physical parameters, defined in
`aberrations/_functions.py`. Throughout, \(k = |\mathbf{k}|\) is the spatial
frequency in Å⁻¹, \(\lambda\) the electron wavelength in Å, and
\(\theta = \operatorname{atan2}(k_x, k_y)\) the azimuth of \(\mathbf{k}\).

### Defocus and astigmatism

\[
\chi_{\mathrm{defocus}} = -\pi\lambda k^2 \cdot
\tfrac{1}{2}\Big[d_u + d_v + (d_v - d_u)\cos\big(2(\theta + \phi)\big)\Big]
\]

\(d_u\), \(d_v\) are the defocus along two orthogonal axes (Å,
positive = underfocus, the standard cryo-EM convention) and \(\phi\)
(`dfang`) is the astigmatism angle in degrees, converted to radians
internally. Isotropic defocus is the special case \(d_u = d_v\), where
the \(\cos\) term vanishes and \(\chi\) depends only on \(|k|\).
`dfv` defaults to `dfu` when omitted, so `dfu` alone specifies isotropic
defocus.

The plane these values are measured from depends on the scattering model,
and a propagated exit wave requires a midplane correction; see
[Conventions](conventions.md#the-defocus-reference-plane).

### Spherical aberration

\[
\chi_{\mathrm{cs}} = \tfrac{\pi}{2}\lambda^3 k^4 C_s
\]

with \(C_s\) (`cs`) in Å. The term is a pure phase that grows as \(k^4\)
and dominates \(\chi\) at high spatial frequency. It has the opposite sign
to the defocus term under underfocus, and their partial cancellation defines
the Scherzer defocus (Scherzer 1949).

### Higher-order, non-rotationally-symmetric terms

Beam tilt, trefoil (3-fold astigmatism), and tetrafoil (a combination of
4-fold astigmatism, \(n{=}4,\ m{=}{\pm}2\), and true 4-fold tetrafoil,
\(n{=}4,\ m{=}{\pm}4\); spherical aberration itself is the \(m{=}0\)
member of the same \(n{=}4\) family, and `fn.cs` handles it separately)
break the radial symmetry that defocus and \(C_s\) share (Zemlin et al.
1978; Zivanov et al. 2020):

\[
\chi_{\mathrm{tilt}} = -2\pi\lambda^2 C_s k^2\big(\sin\phi_y\, k_y + \sin\phi_x\, k_x\big)
\]
\[
\chi_{\mathrm{trefoil}} = t_1 k^3 \sin(3\theta) + t_2 k^3 \cos(3\theta)
\]
\[
\chi_{\mathrm{tetrafoil}} = q_1 k^4\cos(2\theta) + q_2 k^4\sin(2\theta) + q_3 k^4\cos(4\theta) + q_4 k^4\sin(4\theta)
\]

Here \(\phi_x\), \(\phi_y\) are the beam-tilt angles (`tiltx`, `tilty`, in
radians), \(t_1\), \(t_2\) the trefoil coefficients (`trefoil1`, `trefoil2`,
in rad Å³) and \(q_1\)–\(q_4\) the tetrafoil coefficients
(`tetrafoil1`–`tetrafoil4`, in rad Å⁴).

The figure below isolates each rotationally asymmetric term against
isotropic defocus, plotting \(\mathrm{Im}[T(k)]\), the phase-contrast
transfer that produces the Thon rings of a power spectrum (Thon 1966), over
the 2D frequency plane:

![Im[T(k)] over the 2D frequency plane for isotropic defocus, astigmatism, trefoil, and tetrafoil, each isolated.](../assets/images/aberrations-modes-2d.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Im[T(k)] over the 2D frequency plane for isotropic defocus, astigmatism, trefoil, and tetrafoil, each isolated.
///

Isotropic defocus gives concentric rings. Astigmatism stretches them into
ellipses whose principal defocus values are `dfu` and `dfv`, trefoil gives
the pattern threefold lobes, and tetrafoil fourfold lobes. With any of the
three, the CTF no longer depends on \(|k|\) alone.

### Phase shift and amplitude contrast

A phase plate adds a phase offset \(\phi_0\) (`phaseshift`, in radians) to
the scattered wave, \(\chi_{\mathrm{phaseshift}} = -\phi_0\). Three models
of the plate are available through `phase_plate`:

| `phase_plate` | Phase applied | Settings |
|---|---|---|
| `"ideal"` (default) | \(\phi_0\) at every \(k > 0\) | none |
| `"volta"` | \(\phi_0\,\big(1 - e^{-k^2/2k_c^2}\big)\), the finite charged spot of a Volta phase plate (Danev et al. 2014) | `phase_plate_cuton` \(k_c\), 0.005 Å⁻¹ when unset |
| `"laser"` | The standing-wave profile of the laser phase plate (Schwartz et al. 2019) | the `lpp_*` fields; requires `aberration_backend="torch_ctf"` |

Under the nonlinear model the offset is set to zero at \(k = 0\), so that the
unscattered beam is the phase reference.

For `aberration_model="linear"` with `specimen_absorption=False` (see below),
amplitude contrast is also represented in this term, as \(\arccos(\alpha)\)
subtracted from \(\phi_0\). This is the convention of CryoSPARC (Punjani et
al. 2017), `phase_shift - arccos(amp_contrast)`.

### The isotropic 1D curve

Putting defocus and Cs together at typical 300 kV single-particle values
(2 µm defocus, 2.7 mm \(C_s\)) gives the familiar oscillating CTF curve:

![Re[T(k)] and Im[T(k)] vs. spatial frequency, at 2 um defocus and 2.7 mm Cs, 300 kV. Dotted lines mark the first several zero crossings of Im[T(k)].](../assets/images/aberrations-ctf-1d.png){ width="700" }
///caption
Re[T(k)] and Im[T(k)] vs. spatial frequency, at 2 um defocus and 2.7 mm Cs, 300 kV. Dotted lines mark the first several zero crossings of Im[T(k)].
///

\(\mathrm{Im}[T(k)] = -\sin\chi(k)\) is the phase-contrast transfer
function: its zero crossings are the spatial frequencies at which a
power spectrum's Thon rings pass through zero, and the frequency spacing
between crossings decreases with \(k\) because \(\chi(k)\) is quadratic
in \(k\) near \(k=0\) (defocus-dominated) and quartic further out
(\(C_s\)-dominated).

## `nonlinear` vs. `linear` aberration models

`aberration_model` determines how the output of `forward()` is interpreted
and where amplitude contrast enters.

`"nonlinear"` (the default) returns the complex aberrated exit wave, whose
squared modulus is the image. It applies to every `scattering_model` that
returns a complex exit wave. The image \(|\psi|^2\) is nonlinear in the
specimen potential.

`"linear"` is the weak-phase-object model (Erickson & Klug 1971), in which
the image is \(1 + 2\,\mathrm{CTF} \otimes V_{\mathrm{proj}}\) and is linear
in the potential. It applies to `scattering_model="ctf"`, whose output is the
real projected potential, and returns the negated real part of the aberrated
field. The sign follows from the convention that \(\chi\) is negative for
underfocus: with the \(\arccos\alpha\) offset and \(\gamma = -\chi\),
\(\mathrm{Re}[e^{-i\chi'}] = \cos(\gamma - \arccos\alpha)\) is the negative
of the weak-phase CTF \(-\sqrt{1-\alpha^2}\sin\gamma - \alpha\cos\gamma\).
After negation a weak object has the same contrast under `"ctf"` as under
every other `scattering_model`.

`specimen_absorption` states whether the exit wave already carries amplitude
contrast. With `True` (the default) the wave models have applied it upstream
(`potential.apply_amplitude_contrast`) and `Aberration` adds none. With
`False`, which `ExitWave.apply_ctf` sets for the real projection of the
`"ctf"` model, `Aberration` adds it to \(\chi\) as described above.

The imaging objects and reconstructors do not expose `aberration_model`.
They select `"linear"` when `scattering_model="ctf"` and `"nonlinear"`
otherwise, since the two settings must agree. Only code that constructs
`Aberration`, `Detector` or `TransferFunction` directly passes it.

## Envelopes

Four independent multiplicative amplitude envelopes can be applied to the
transfer function, each damping high-resolution signal for a different
physical reason (`aberrations/_envelopes.py`).

| Envelope | Physical cause | Parameter |
|---|---|---|
| B-factor | Specimen/detector-side blurring, lumped into one empirical Gaussian (Rosenthal & Henderson 2003) | `bfactor` (Å²) |
| Spatial coherence | Finite beam convergence semi-angle (Frank 1973) | `convergence_angle` (mrad) |
| Temporal coherence | Chromatic aberration from energy spread, high-tension and lens-current instability (Hanszen & Trepte 1971; Wade & Frank 1977) | `cc`, `energy_spread` (eV), `deltaV_V`, `deltaI_I` |
| Dose | Cumulative radiation damage (Grant & Grigorieff 2015) | `dose_envelope=True`, per-image `dose` |

\[
E_B = e^{-B k^2/4}, \qquad
E_{C_s} = \exp\!\Big[-\big(\tfrac{\pi\,\alpha_c}{\lambda}\big)^2\big(C_s\lambda^3 k^3 - \lambda\, \bar{d}\, k\big)^2\Big], \qquad
E_{C_c} = \exp\!\Big[-\tfrac12\big(\pi\lambda\, \sigma_f\, k^2\big)^2\Big]
\]

where \(\alpha_c\) is the convergence semi-angle, \(\bar d\) the mean
defocus (positive for underfocus, so the two terms of the spatial envelope
partly cancel), and \(\sigma_f = C_c\sqrt{(\sigma_E/U)^2 + (\Delta V/V)^2 + (2\Delta I/I)^2}\)
the standard deviation of the focal spread from energy spread and
high-tension and lens-current instabilities (Hanszen & Trepte 1971), with
\(C_c\) the chromatic aberration coefficient and \(U\) the accelerating
voltage. `energy_spread` is the full width at half maximum (FWHM) with which
a source is specified; it enters as \(\sigma_E = \mathrm{FWHM}/2\sqrt{2\ln 2}\),
and \(\Delta V/V\), \(\Delta I/I\) are rms values. The user-facing `cc`
(`Envelopes.cc`, `ExitWave.intensity(cc=)` and the config field) is in mm;
the low-level `Aberration(cc=)` and `cc_envelope` take Å.
The dose envelope follows the empirically fitted critical exposure of
Grant & Grigorieff (2015), \(N_e(k) = a k^b + c\), the exposure after which the diffracted
intensity at frequency \(k\) has fallen to \(1/e\). A frame recorded at
cumulative exposure \(N\) therefore carries \(\exp(-N/2N_e)\) of its
undamaged amplitude, and the envelope of an image is that decay averaged
over the exposure interval the image spans. A single-particle image stands for an exposure-filtered movie sum,
whose signal envelope at equal noise is

\[
E_\text{dose}(k) = \sqrt{\frac{1}{D}\int_{N_0}^{N_0+D} e^{-N/N_e(k)}\,dN}
= \sqrt{\frac{N_e}{D}\left(e^{-N_0/N_e} - e^{-(N_0+D)/N_e}\right)},
\]

with \(D\) the dose of the image and \(N_0 = 0\). A tilt of a tilt series
is a plain short exposure after the pre-exposure \(N_0\) of the earlier
tilts, and takes the unweighted mean \(\frac{1}{D}\int e^{-N/2N_e}\,dN\)
over its own interval instead. At 40 e⁻/Å² the weighted form is 0.58,
0.46 and 0.35 at 10, 6.7 and 3.7 Å. Damage starts at zero exposure, and
the constant \(c\) is a fitted term of \(N_e\) that does not act as an
onset dose.

The fit was measured at 300 kV. At another voltage \(N_e\) is divided by the
damage per incident electron relative to 300 kV. Peet et al. (2019) measured
that ratio on two-dimensional crystals of paraffin and purple membrane as
1.57 ± 0.03 at 100 keV. Over the same step the elastic cross section of
carbon, which scales as \(1/\beta^2\), rises by 2.01 ± 0.05 and the
inelastic cross section by 1.51 ± 0.1, so the damage follows the inelastic
cross section, which they found linear in \(1/\beta^2\) with a different
slope and intercept from the elastic one. The damage per electron is
therefore taken as proportional to \(a + 1/\beta^2\), with \(a = 1.27\)
fixed by the measured ratio, so that

\[
N_e(k; V) = N_e(k; 300\,\text{kV})\,
\frac{a + 1/\beta^2(300\,\text{kV})}{a + 1/\beta^2(V)}.
\]

The factor is 1 at 300 kV, 0.637 at 100 kV, the measured \(1/1.57\) that
RELION also applies (Naydenova et al. 2019), and 0.877 at 200 kV, where it
is an interpolation (see [Limitations](#limitations)).

`Envelopes(dose_envelope_target=...)` selects where the envelope acts.
The default, `"transfer_function"`, multiplies the transfer function and so
filters the whole exit wave, solvent included. Every generator can instead
apply it to the specimen's three-dimensional potential before the
solvent is added (`"specimen"`, `potential.apply_dose_damage`), as a radial
envelope in 3D Fourier space. By the projection-slice theorem this is the same
filter on the projected specimen, but the ice blended in afterwards is left
undamaged. A particle in ice is imaged through its potential less that of the
water it displaces, and the critical exposures of Grant & Grigorieff (2015)
were measured on that contrast, so the envelope acts on the contrast. A
particle stack filters the occupancy that weights the ice with the specimen's
own envelope, which conserves the volume of water displaced. Micrographs and
tilt series filter the specimen less the mean potential of the ice it
displaces, and restore that mean afterwards, which gives the same contrast at
low resolution without a second occupancy per exposure. With the envelope on
the potential
alone the displaced water keeps its full depth, and at low resolution, where
the two nearly cancel, the contrast fades several times faster than measured:
a 70S ribosome at 40 e⁻/Å² kept 0.62 of its amplitude between 50 and 33 Å,
where the envelope is 0.92, and 0.78 with the occupancy filtered.

The solvent does not fade with dose in the way the specimen does. On raw EER
movies of EMPIAR-11461 (Harder et al. 2023) and EMPIAR-11377
(Fromm et al. 2023), the power of the 3.7 Å
water ring per fraction is constant to within about 10 % across 40 to
50 e⁻/Å², where the protein-calibrated critical exposure (about 5 e⁻/Å² at
3.7 Å) would leave under 2 % of the ring amplitude by the final fraction. The
solvent loses coherence between frames instead (see [Ice](ice.md)).

A micrograph's specimen is damaged while it is assembled. `Field.draw`
builds its specimen for the one exposure that
images it, so a regenerated specimen is damaged for the dose of the next
micrograph; the ice is blended into a copy of the undamaged specimen, and the
difference, which is the weighted ice alone, is added once the specimen has
been damaged. A pre-assembled volume, and the single volume of a tilt series,
are imaged at more than one exposure. They are held as the 3D spectrum of the
dry specimen (`fft.RadialSpectrum`) together with the ice blended into it, and
each exposure's damaged volume is produced by one inverse transform of the
spectrum under that exposure's envelope. For a tilt series the exposure of
tilt \(i\) is its own dose after the pre-exposure of the tilts before it. At 200 × 576 × 576 voxels this costs
0.03 s per tilt on a GPU (0.55 s on the host), against 0.3 s for the tilt's
multislice, and resident memory of four volumes (the volume, the spectrum, the
inverse transform's scratch and the ice) where the transfer-function path
holds one. The damage filter is applied to the padded, tapered volume that is
tilted. It is periodic, so it couples opposite faces of that volume over its
real-space width: laterally this lies in the padding beyond the coverage any
tilt samples, and at the Z faces it is the same approximation the particle
generators make on their box.

On the specimen path the envelope is the explicit frame sum
(`potential.frame_damage_envelope`) rather than either closed form. A movie
is a sum of frames, each imaging the specimen at a different accumulated dose
and recombined under per-frequency weights, so the signal that survives is the
weight-average of the frames' own damage states,

\[
E(k) = \frac{\sum_i w_i(k)\, q_i(k)}{\sum_i w_i(k)},
\qquad q_i(k) = e^{-N_i / 2 N_e(k)},
\]

evaluated from the run's own frame count and, where it has them, its measured
weights. The two closed forms above are its limits: the unweighted one is
\(w_i = 1\), and the exposure-filtered one is the Grant and Grigorieff
optimal filter \(w_i \propto q_i\) renormalised to fixed noise. That
normalisation is a property of how the frames were combined, which the
detector stage applies separately together with its noise gain, so the
specimen path uses the frame sum. Rendering each
frame's damage state separately and combining the intensities gives the same
image to within 0.06 to 0.14 % of its contrast on three real specimens in ice.

![Left: the four envelopes in isolation, plus their product (B x Cs x Cc). Right: the same isotropic CTF curve from above, with and without the combined B/Cs/Cc envelope applied.](../assets/images/aberrations-envelopes.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left: the four envelopes in isolation, plus their product (B x Cs x Cc). Right: the same isotropic CTF curve from above, with and without the combined B/Cs/Cc envelope applied.
///

Each envelope sets a different resolution limit. Their product damps the
outer oscillations of the CTF to near zero and defines the information
limit, the spatial frequency at which the Thon rings of a micrograph fade,
which can lie well inside the detector's Nyquist frequency.

`bfactor` is the one term that can also be set at construction:
`Aberration(..., bfactor=...)` and `ExitWave.apply_ctf(bfactor=...)` override
any `"bfactor"` key in `ctf_params`, since it is usually one calibration
value shared by a batch. Every other `ctf_params` key is per-image and is set
through the dict only; `Aberration.__init__` raises `TypeError` when given
one.

### Integration over the focal spread { #temporal-coherence-is-integrated-not-enveloped }

A spread of beam energies is, through chromatic aberration, a spread of
defocus, and the detector records the sum of the intensities formed at
each defocus. \(E_{C_c}\) is the Gaussian average of the defocus phase
itself, so applying it to the wave is exact for the part of the image that
is linear in the scattered wave. It is not exact for the part that is
quadratic. Two scattered beams at \(\mathbf k_1\) and \(\mathbf k_2\)
interfere into intensity at \(\mathbf k_1 - \mathbf k_2\), and averaging
that term over a Gaussian focal spread damps it by

\[
T(\mathbf k_1, \mathbf k_2) = \exp\!\Big[-\tfrac12\big(\pi\lambda\sigma_f\big)^2\big(k_1^2 - k_2^2\big)^2\Big],
\]

the transmission cross-coefficient (Ishizuka 1980), where the envelope on
the wave damps it by \(E_{C_c}(k_1)E_{C_c}(k_2)\). The two differ most for
beams at the same \(|\mathbf k|\), whose interference no focal spread can
damp and the envelope suppresses. The envelope also does not conserve
electrons: the intensity it removes from the high-frequency scattering is
absent from the image rather than redistributed.

When `cc` is set, the image is therefore formed as the incoherent sum
\(\sum_i w_i \lvert \psi \ast h(\Delta f + \delta_i) \rvert^2\), over a
Gauss-Hermite quadrature of the focal spread with nodes \(\delta_i\) and
weights \(w_i\), where \(h\) is the point-spread function at the given
defocus (`aberrations.FocalSpread`, applied by `ExitWave.intensity`), and the
transfer function carries no \(E_{C_c}\). The node count is chosen from the
largest phase a frequency pair on the grid can accumulate: 16 at 300 kV
and 1 Å/px with `oversample = 2`, 91 at 120 kV. Each node costs one
inverse FFT of the wave. `Envelopes(temporal_coherence="envelope")`
(config `temporal_coherence`) restores the envelope. The linear model,
`scattering_model = "ctf"`, is linear in the transfer function, so the
envelope is that sum, and it keeps the envelope either way.

Measured on 6BDF (Campbell et al. 2015) at 1 Å/px against the integrated image, with
\(C_c = 2.7\) mm and a 0.7 eV source: in 2000 Å of ice at 300 kV the
envelope is 0.4% low in mean intensity and 0.7% low in image power below
10 Å; in box-depth ice both differences are below 0.05%; at 120 kV the
envelope is 5.1% low in mean intensity and 4-14% off in image power across
the band. The integration agrees with abTEM's own weighted ensemble (Madsen & Susi
2021) over a Gaussian defocus distribution to \(8\times10^{-10}\) of the image contrast.

The simulators apply the integration by default: `cc` is 2.7 mm (the
Titan Krios objective) in `Envelopes` and in every simulation config, with
`energy_spread` 0.7 eV, and `cc = 0` disables it. An image formed at a
single defocus with no temporal coherence loss carries, at 300 kV, 1 Å/px
and those values, 15% more power than the integrated one in the shell
nearest Nyquist and 3% more at 3.3 Å; at 120 kV, 8.7 times more at Nyquist.
An energy filter does not remove the focal spread. The source's 0.3-0.7 eV
spread lies inside any zero-loss slit, and the objective lens has already
focused each electron by its energy before the filter selects it; the
filter removes the inelastically scattered electrons, a separate population
(see [Mean-free-path absorption](scattering/index.md#mean-free-path-absorption-support)).
`Reconstructor` takes no `Envelopes` and runs without the focal spread, so
the attenuation the data carry from it remains in the reconstructed volume.

## `aberration_backend`: `"legacy"` vs. `"torch_ctf"`

`aberration_backend` selects the implementation that computes the transfer
function. It is a field of `Optics`, an argument of
`ExitWave.apply_ctf(backend=...)`, and a config field of the three
`specter simulate` commands. `"legacy"` (the default) is `Aberration` as
described on this page. `"torch_ctf"` substitutes
`ctf.LegacyAberrationAdapter`, an implementation built on
[torch-ctf](https://github.com/teamtomo/torch-ctf). Both have the same
`forward(exitwave, ctf_params)` signature and apply the same B-factor,
spatial-coherence and temporal-coherence envelopes. The differences between
them are listed under [Limitations](#limitations).

`LegacyAberrationAdapter` takes the same `ctf_params` dict as `"legacy"` and
converts it to `CTFParameters`, the parameter container that
`TransferFunction` consumes. The units of `CTFParameters` differ from those
of the dict: defocus in micrometres, spherical aberration in millimetres,
angles in degrees, and dimensionless Zernike coefficients. The API of both
classes is documented in [specter.ctf](../api/ctf.md).

The laser phase plate (Schwartz et al. 2019) is available under `"torch_ctf"`
only. Its settings, `lpp_params` (the `lpp_*` config fields), are a
constructor argument of `LegacyAberrationAdapter`, since they describe one
instrument configuration shared by every image.

## Limitations

- **Damage on the specimen path is isotropic.** In a tilt series the damaged
  specimen is a radial filter of one 3D volume, so a structure is damaged
  according to the dose it has received, independently of the directions
  from which it was received.
- **A pre-assembled specimen requires one dose per forward pass.** Every
  image of a batch shares one specimen volume, and the damage filter serves
  the batch; images with different doses must be simulated in separate
  calls.
- **The critical exposure at 200 kV is interpolated.** The damage ratio is
  measured at 100 kV only, and the factor 0.877 at 200 kV follows from the
  \(a + 1/\beta^2\) form fixed at 100 and 300 keV; outside 100 to 300 kV the
  form is an extrapolation. The factor of 0.80 that RELION,
  cisTEM and MotionCor3 apply at 200 kV is a convention rather than a
  measurement: it equals the elastic ratio
  \(\beta^2(200\,\text{kV})/\beta^2(300\,\text{kV})\), and the "about 25%
  lower" critical exposure at 200 kV of Grant & Grigorieff (2015) rests on an
  elastic cross section as well. Danev et al. (2026) found that the fit
  scaled by 0.75 predicted a worse resolution than a 200 kV pre-exposure
  series reached, and that taking the exposure at 82% of its measured value
  brought the prediction close to the data, an effective factor of about
  0.91. They named the accuracy of the damage model for that specimen and
  support film, and a decline in emission current during the session, as
  possible causes, so the result supports a factor above 0.80 without
  measuring it.

- **`torch_ctf` cannot express tetrafoil.** `LegacyAberrationAdapter` has no
  mapping for `tetrafoil1`–`tetrafoil4`, which a CryoSPARC `.cs` file can
  carry. A nonzero value raises `NotImplementedError` naming the terms; a
  zero value is accepted.
- **`torch_ctf` has no tilt-series dose envelope.** `CTFParameters` carries a
  single dose, so a nonzero `pre_exposure` raises `NotImplementedError`. The
  dose envelope of a tilt series requires the `"legacy"` backend.
- **`torch_ctf` and `Aberration` place amplitude contrast differently.**
  For the linear model `ExitWave.apply_ctf` passes \(\alpha\) to both, but
  `Aberration` adds \(\arccos\alpha\) to \(\chi\) while torch-ctf's complex
  CTF is \(e^{-i(\chi - \arcsin\alpha)}\), \(i\) times the former. Each
  therefore reads the weak-phase contrast off a different part of the
  aberrated field (negated real part for `Aberration`, negated imaginary part
  for `TransferFunction` under `specimen_absorption=False`), and the two give
  the same image. Under `specimen_absorption=True` neither applies an offset
  and both take the negated real part.
- **`torch_ctf` has no native-units entry point.** Parameters already in the
  units of torch-ctf, or in RELION's convention, reach `CTFParameters` only
  by constructing it directly; no adapter exists for those conventions.

## References

- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Danev, R., Buijsse, B., Khoshouei, M., Plitzko, J. M., & Baumeister, W.
  (2014). Volta potential phase plate for in-focus phase contrast
  transmission electron microscopy. *Proceedings of the National Academy of
  Sciences*, 111(44), 15635–15640.
  [doi:10.1073/pnas.1418377111](https://doi.org/10.1073/pnas.1418377111)
- Danev, R., Yanagisawa, H., Yamashita, K., Eisenstein, F., & Kikkawa, M.
  (2026). Atomic resolution cryo-EM at 200 keV. *IUCrJ*, 13(4), 343–353.
  [doi:10.1107/S2052252526004100](https://doi.org/10.1107/S2052252526004100)
- Erickson, H. P., & Klug, A. (1971). Measurement and compensation of
  defocusing and aberrations by Fourier processing of electron micrographs.
  *Philosophical Transactions of the Royal Society of London. B, Biological
  Sciences*, 261(837), 105–118.
  [doi:10.1098/rstb.1971.0040](https://doi.org/10.1098/rstb.1971.0040)
- Frank, J. (1973). The envelope of electron microscopic transfer functions
  for partially coherent illumination. *Optik*, 38, 519–536. Reprinted in
  J. Frank, *Single-particle cryo-electron microscopy* (pp. 51–68), World
  Scientific, 2018.
  [doi:10.1142/9789813234864_0003](https://doi.org/10.1142/9789813234864_0003)
- Fromm, S. A., O'Connor, K. M., Purdy, M., Bhatt, P. R., Loughran, G.,
  Atkins, J. F., Jomaa, A., & Mattei, S. (2023). The translating bacterial
  ribosome at 1.55 Å resolution generated by cryo-EM imaging services.
  *Nature Communications*, 14(1), 1095.
  [doi:10.1038/s41467-023-36742-3](https://doi.org/10.1038/s41467-023-36742-3)
- Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
  single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
  *eLife*, 4, e06980.
  [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)
- Hanszen, K. J., & Trepte, L. (1971). Der Einfluß von Strom- und
  Spannungsschwankungen sowie der Energiebreite der Strahlelektronen auf
  Kontrastübertragung und Auflösung des Elektronenmikroskopes. *Optik*, 32,
  519–538.
- Harder, O. F., Barrass, S. V., Drabbels, M., & Lorenz, U. J. (2023). Fast
  viral dynamics revealed by microsecond time-resolved cryo-EM. *Nature
  Communications*, 14(1), 5649.
  [doi:10.1038/s41467-023-41444-x](https://doi.org/10.1038/s41467-023-41444-x)
- Ishizuka, K. (1980). Contrast transfer of crystal images in TEM.
  *Ultramicroscopy*, 5(1–3), 55–65.
  [doi:10.1016/0304-3991(80)90011-X](https://doi.org/10.1016/0304-3991(80)90011-X)
- Kirkland, E. J. (2010). *Advanced computing in electron microscopy* (2nd
  ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
- Madsen, J., & Susi, T. (2021). The abTEM code: Transmission electron
  microscopy from first principles. *Open Research Europe*, 1, 24.
  [doi:10.12688/openreseurope.13015.2](https://doi.org/10.12688/openreseurope.13015.2)
- Naydenova, K., McMullan, G., Peet, M. J., Lee, Y., Edwards, P. C., Chen,
  S., Leahy, E., Scotcher, S., Henderson, R., & Russo, C. J. (2019). CryoEM
  at 100 keV: a demonstration and prospects. *IUCrJ*, 6(6), 1086–1098.
  [doi:10.1107/S2052252519012612](https://doi.org/10.1107/S2052252519012612)
- Peet, M. J., Henderson, R., & Russo, C. J. (2019). The energy dependence
  of contrast and damage in electron cryomicroscopy of biological molecules.
  *Ultramicroscopy*, 203, 125–131.
  [doi:10.1016/j.ultramic.2019.02.007](https://doi.org/10.1016/j.ultramic.2019.02.007)
- Penczek, P. A. (2010). Image restoration in cryo-electron microscopy.
  *Methods in Enzymology*, 482, 35–72.
  [doi:10.1016/S0076-6879(10)82002-6](https://doi.org/10.1016/S0076-6879(10)82002-6)
- Punjani, A., Rubinstein, J. L., Fleet, D. J., & Brubaker, M. A. (2017).
  cryoSPARC: Algorithms for rapid unsupervised cryo-EM structure
  determination. *Nature Methods*, 14(3), 290–296.
  [doi:10.1038/nmeth.4169](https://doi.org/10.1038/nmeth.4169)
- Rosenthal, P. B., & Henderson, R. (2003). Optimal determination of
  particle orientation, absolute hand, and contrast loss in single-particle
  electron cryomicroscopy. *Journal of Molecular Biology*, 333(4), 721–745.
  [doi:10.1016/j.jmb.2003.07.013](https://doi.org/10.1016/j.jmb.2003.07.013)
- Scherzer, O. (1949). The theoretical resolution limit of the electron
  microscope. *Journal of Applied Physics*, 20(1), 20–29.
  [doi:10.1063/1.1698233](https://doi.org/10.1063/1.1698233)
- Schwartz, O., Axelrod, J. J., Campbell, S. L., Turnbaugh, C., Glaeser,
  R. M., & Müller, H. (2019). Laser phase plate for transmission electron
  microscopy. *Nature Methods*, 16(10), 1016–1020.
  [doi:10.1038/s41592-019-0552-2](https://doi.org/10.1038/s41592-019-0552-2)
- Thon, F. (1966). Zur Defokussierungsabhängigkeit des Phasenkontrastes bei
  der elektronenmikroskopischen Abbildung. *Zeitschrift für Naturforschung
  A*, 21(4), 476–478.
  [doi:10.1515/zna-1966-0417](https://doi.org/10.1515/zna-1966-0417)
- Wade, R. H., & Frank, J. (1977). Electron microscope transfer functions
  for partially coherent axial illumination and chromatic defocus spread.
  *Optik*, 49, 81–92.
- Yeo, J., & Loh, N. D. (2026). Pursuing the physics of cryo-EM image
  formation. In *Current approaches to cryo-electron microscopy* (Progress in
  Molecular Biology and Translational Science, pp. 41–69). Elsevier.
  [doi:10.1016/bs.pmbts.2026.05.001](https://doi.org/10.1016/bs.pmbts.2026.05.001)
- Zemlin, F., Weiss, K., Schiske, P., Kunath, W., & Herrmann, K.-H. (1978).
  Coma-free alignment of high resolution electron microscopes with the aid of
  optical diffractograms. *Ultramicroscopy*, 3, 49–60.
  [doi:10.1016/S0304-3991(78)80006-0](https://doi.org/10.1016/S0304-3991(78)80006-0)
- Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of
  high-order aberrations and anisotropic magnification from cryo-EM data sets
  in *RELION*-3.1. *IUCrJ*, 7(2), 253–267.
  [doi:10.1107/S2052252520000081](https://doi.org/10.1107/S2052252520000081)
