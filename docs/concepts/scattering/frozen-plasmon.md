# Frozen-plasmon forward model

The frozen-plasmon model simulates the zero-loss image of an exposure as an
incoherent sum over frozen specimen states, following Himes & Grigorieff
(2021). Each state is propagated by multislice with a complex potential whose
imaginary part is derived from an inelastic loss spectrum, and the solvent
moves between states. The model uses the multislice, optics and detector code
of the rest of the forward model and is available from Python only
(`specter.inelastic`, `specter.imaging.simulate_frozen`). No config field or
command selects it, because a real-valued potential volume does not carry the
composition, source strengths and solvent trajectory the model requires.

!!! example "In code"
    This page is the theory behind [Inelastic scattering and energy filtering](../../tutorials/inelastic.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.inelastic.PlasmonFilter`, `AtomicPlasmonSpecimen`,
    `BrownianCoordinates`, `PotentialDoseDamage` and `FrozenPlasmonForward`;
    `specter.imaging.simulate_frozen`;
    `IterativeScattering.multislice_absorptive`.

## Paired potentials

A specimen state consists of two real fields on the same grid, both in volts:
the elastic potential \(V(\mathbf{r})\) and an absorption source
\(S(\mathbf{r})\) (`PotentialState`). `AtomicPlasmonSpecimen` renders both
from the same coordinates. The elastic potential is the atomic potential of
the particle plus that of explicit pseudo-water centres, weighted by the
solvent fraction that the particle leaves free. The source deposits a
strength \(c_j\), in V Å³ per centre, at every scattering centre \(j\):

\[
S(\mathbf{r}) = \sum_j c_j\,\delta(\mathbf{r} - \mathbf{r}_j),
\]

deposited onto the voxel grid, with the water term weighted by the same
solvent fraction as the elastic potential. The strengths are
inputs, one per atomic number and one for water.

### Source strength

For a uniform material of number density \(n\) (Å⁻³) and inelastic mean free
path \(\Lambda\) (Å), the imaginary potential that attenuates the intensity
as \(\exp(-z/\Lambda)\) is \(V_{ab} = 1/(2\sigma\Lambda)\), with \(\sigma\)
the [interaction parameter](index.md#two-numbers-set-the-whole-propagation-problem)
(Vulović et al. 2013). Divided among the centres, the strength per centre is

\[
c = \frac{1}{2\,\sigma\,\Lambda\,n} .
\]

Different species may take different strengths in proportion to their
inelastic cross sections.

## Angular distribution of the loss

Inelastic scattering is delocalised: an electron loses energy \(E\) to the
specimen over a transverse range set by the characteristic angle
\(\theta_E = E / (2eU)\), with \(eU\) the beam energy. `PlasmonFilter`
represents this as a transverse filter applied to each sampled slice of the
source. Given a single-scattering energy-loss spectrum \(p(E)\) without its
zero-loss peak, normalised to unit area over 7.5–100 eV, the energy-integrated
Lorentzian angular distribution at scattering angle \(\theta = \lambda q\) is

\[
D(q) = \int_{7.5\,\mathrm{eV}}^{100\,\mathrm{eV}}
       \frac{p(E)}{\theta^2 + \theta_E^2}\,dE ,
\]

and the filter is its square root, normalised to one at zero frequency
(Himes & Grigorieff 2021, Eqs. 8–9):

\[
K(q) = \sqrt{D(q)/D(0)} .
\]

Because \(K(0) = 1\), the filter redistributes the source transversely
without changing its mean. The magnitude of the absorption is therefore set
entirely by the source strengths, and the spectrum sets only its spatial
form.

`PlasmonFilter.from_csv` reads \(p(E)\) from a two-column file
(`energy_eV,loss_density`) and requires a provenance string.
`PlasmonFilter.approximate_drude` substitutes a Drude loss function peaked at
20.8 eV with 8 eV damping (see [Limitations](#limitations)).

## Propagation

`IterativeScattering.multislice_absorptive` propagates the two fields
together. Both are sampled in the beam frame under the same pose, the filter
is applied to each transverse slice of the source, and the result is the
imaginary part of that slice's potential:

\[
t_i = \exp\!\Big(i\,\sigma\,\Delta z\,\big[V_i + i\,(K * S_i)\big]\Big),
\]

where \(*\) denotes transverse convolution. The recursion is otherwise that of
[multislice](multislice.md#the-recursion). Without a filter the source is
used as the imaginary potential directly, which gives the mean-free-path
model of the [scattering overview](index.md#mean-free-path-absorption-support)
through the same operators.

The filter is applied after beam-frame sampling, so under tilt it acts
transverse to the beam. Each source slice is sampled with a halo of
`padding` pixels (32 by default) beyond the propagation canvas, so that
material outside the field contributes to the absorption inside it. Beyond
the supplied volume the source is zero. `padding=0` makes the convolution
periodic over the canvas, which is appropriate for a laterally uniform slab.
The instance must be constructed with `scattering_model="multislice"` and
`alpha=0`; both fields have shape `(B, Z, Y, X)` and carry gradients.

## Exposure integration

An exposure is a sequence of physical frames with doses \(d_f\) (e⁻/Å²),
each divided into `substeps` frozen states of equal dose
(`exposure_steps`). Each state \(s\) is propagated, passed through the optics
\(\mathcal{O}\), and its intensity added with its dose as weight:

\[
I_f = \frac{1}{d_f} \sum_{s \in f} d_s\,
      \big|\mathcal{O}\,\psi_s\big|^2 .
\]

The sum is over intensities, so states within a frame add incoherently. The
detector then records each frame once from \(I_f\) and \(d_f\)
(`Detector.from_intensity`); substeps do not create additional readouts, and
the detector is constructed with `n_frames=1`.

### Solvent motion

Between states the pseudo-water centres perform a random walk whose mean
squared displacement grows linearly with dose (`BrownianCoordinates`):

\[
\big\langle |\Delta\mathbf{r}|^2 \big\rangle = m\,\Delta d ,
\]

with \(m\) the `water_msd_per_dose` in Å² per e⁻/Å² and \(\Delta d\) the dose
between states; each Cartesian component is Gaussian with variance
\(m\,\Delta d/3\). Positions are evaluated at each state's dose midpoint and
wrapped periodically in the box. The walk is seeded and replayed identically
for a fixed exposure schedule. A different number of substeps draws a
different trajectory, so a convergence study in `substeps` compares ensemble
statistics or reuses a common precomputed trajectory. In a tilt acquisition
the dose, and with it the solvent motion, accumulates across tilts in
acquisition order.

### Radiation damage

`PotentialDoseDamage` optionally multiplies the Fourier transform of the
particle's 3D elastic potential by the dose envelope of Grant & Grigorieff
(2015), evaluated at the dose midpoint of each state
([Envelopes](../aberrations.md#envelopes)). The envelope is one at zero
frequency, so the mean potential is preserved. The solvent and the absorption
source are not damped. This damage model replaces the dose envelope of the
transfer function for the same exposure; the two are not combined.

## Example

A homogeneous slab, whose attenuation checks the normalisation. An
`AtomicPlasmonSpecimen` takes the place of `slab` for a particle in moving
water.

```python
import torch
from specter.inelastic import FrozenPlasmonForward, PlasmonFilter, PotentialState
from specter.detectors import Detector
from specter.potential import absorption_potential
from specter.scattering import IterativeScattering

n, nz, dx, voltage = 32, 40, 2.0, 300.0
elastic = torch.full((1, nz, n, n), 4.5)
source = torch.full_like(elastic, absorption_potential(3950.0, voltage))

def slab(step):
    return PotentialState(elastic, source)

# Explicit approximation. padding=0 describes a periodic transverse slab.
filter = PlasmonFilter.approximate_drude(dx, voltage, padding=0)
model = FrozenPlasmonForward(
    IterativeScattering(n, dx, voltage, progressbars=False),
    Detector(dx, noise_model="poisson", n_frames=1),
    filter,
)
result = model(slab, [1.0, 1.0, 1.0], substeps=2, detector_seed=17)
# (frame, batch, y, x); intensities are pre-detector, vacuum-normalized,
# on the images' pixel grid.
print(result.images.shape, result.intensities.mean(), result.metadata)
```

`simulate_frozen` constructs the same engine with the transfer function,
focal spread and camera of the rest of the forward model, from the keywords
that `ExitWave.apply_ctf`, `ExitWave.intensity` and `Image.detect` take:

```python
from specter.imaging import CTF, simulate_frozen

result = simulate_frozen(
    slab,
    filter,
    [1.0, 1.0, 1.0],
    voxel_size=dx,
    voltage=voltage,
    nxy=n,
    ctf=CTF.from_values(10000.0, n=1),
    substeps=2,
    seed=17,
)
```

The state provider supplies everything about the specimen: solvent, crowding
and damage. One `CTF` entry applies to the whole movie, with the defocus
referred to the specimen's midplane. Per-frame optics are available by
passing an `optics` callback to `FrozenPlasmonForward`, and a tilt
acquisition passes one affine pose per physical frame in `poses`. With
`noise=None` the result is differentiable, and `FrozenPlasmonResult.intensities`
holds the pre-detector intensities.

## Limitations

- **No measured loss spectrum is bundled.** `PlasmonFilter.approximate_drude`
  is an analytic stand-in. A parameterisation faithful to Himes & Grigorieff
  (2021) requires a measured single-scattering loss spectrum supplied through
  `PlasmonFilter.from_csv`, together with empirically determined species
  strengths.
- **The absorption magnitude is calibrated, not predicted.** Source strengths
  derived from a mean free path reproduce the mean attenuation only. Agreement
  with an ice mean free path does not validate the spatial spectrum of the
  absorption, which requires an independent comparison.
- **No experimental benchmark.** The model has not been compared with
  experimental energy-filtered images, or with the implementation of Himes &
  Grigorieff (2021) in cisTEM (Grant et al. 2018), for absolute counts,
  protein–ice contrast, exposure-dependent solvent noise or
  objective-aperture effects.
- **Zero-loss channel only.** The model removes inelastically scattered
  electrons from the image. It does not form the image of the energy-loss
  electrons, with their energy-dependent optics, which an unfiltered image
  contains.
- **No material decomposition is inferred.** Source fields and solvent
  trajectories are fixed inputs. Neither reconstructor fits them, and
  `TomogramReconstructor` rejects mean-free-path absorption.
- **The laser phase plate is not available** in `simulate_frozen`.

## References

- Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
  single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
  *eLife*, 4, e06980.
  [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)
- Grant, T., Rohou, A., & Grigorieff, N. (2018). cisTEM, user-friendly
  software for single-particle image processing. *eLife*, 7, e35383.
  [doi:10.7554/eLife.35383](https://doi.org/10.7554/eLife.35383)
- Himes, B., & Grigorieff, N. (2021). Cryo-TEM simulations of amorphous
  radiation-sensitive samples using multislice wave propagation. *IUCrJ*,
  8(6), 943–953.
  [doi:10.1107/S2052252521008538](https://doi.org/10.1107/S2052252521008538)
- Vulović, M., Ravelli, R. B. G., van Vliet, L. J., Koster, A. J., Lazić, I.,
  Lücken, U., Rullgård, H., Öktem, O., & Rieger, B. (2013). Image formation
  modeling in cryo-electron microscopy. *Journal of Structural Biology*,
  183(1), 19–32.
  [doi:10.1016/j.jsb.2013.05.008](https://doi.org/10.1016/j.jsb.2013.05.008)
