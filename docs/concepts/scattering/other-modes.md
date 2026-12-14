# Other propagation modes

Three more propagation modes trade accuracy for speed by different means
than [Rytov](rytov.md): `firstborn` and `kinematic` linearize or
simplify the per-slice scattering, and `projection` discards
slice-to-slice propagation entirely.

!!! example "In code"
    This page is the theory behind [Scattering](../../walkthrough/scattering.md#propagation-models), which shows it step by step with code and figures.

!!! info "Source"
    `Scattering.firstborn`, `.kinematic`, `.projection`, `.ctf`, their
    `IterativeScattering` counterparts, and `scattering.surface_slice_sum`
    for the three single-scatter models under `rotate_mode="surface"`.
    `docs-figures/scattering_accuracy.py` produces the figures.

## First Born

First Born, after Born (1926), is the weak phase object approximation
(Kirkland 2010, Ch. 5): it linearizes each
slice's transmission function \(\exp(i\sigma\Delta z V_z)\) to its
first-order Taylor term before propagating and summing it,

\[
\psi = 1 + i\sigma\Delta z \sum_{z} \mathcal{F}^{-1}\!\big[\mathcal{F}[V_z]\cdot F_z\big]
\]

using the same per-slice Fresnel propagator \(F_z\) as
[Rytov](rytov.md#the-exponentiated-born-series). This is the single-scattering
limit: valid only while the phase accumulated by any one slice is small.

## Kinematic

Kinematic keeps each slice's transmission amplitude exact,
\(\exp(i\sigma\Delta z V_z) - 1\), rather than linearizing it, but still
combines slices by addition rather than multiplication:

\[
\psi = 1 + \sum_{z} \mathcal{F}^{-1}\!\big[\mathcal{F}\big[\exp(i\sigma\Delta z V_z) - 1\big]\cdot F_z\big]
\]

This is the first-order term of the Born series that `multislice` sums
exactly, and so a better single-scattering approximation than `firstborn` in
principle. In practice the two track each other closely, because the error
of both models comes from combining slices by addition instead of
multiplication (see below), and the exact per-slice amplitude changes little.
`kinematic` is available from Python only.

## Where the linearization breaks down

`firstborn` and `rytov` share one complex quantity, \(\Theta =
\sigma\Delta z\sum_z\mathcal{F}^{-1}[\mathcal{F}[V_z]\cdot F_z] = a+ib\),
with \(a = \mathrm{Re}\,\Theta\) and \(b = \mathrm{Im}\,\Theta\). `rytov` is
\(\exp(i\Theta)\), and `firstborn` is its linearization, \(1+i\Theta\).
Their intensities are

\[
|\exp(i\Theta)|^2 = \exp(-2b),
\qquad
|1+i\Theta|^2 = 1 - 2b + a^2 + b^2 .
\]

The Rytov intensity depends only on \(b\). A real phase shift \(a\) rotates
the wave without changing its magnitude, and only \(b\), the part that
Fresnel propagation converts into amplitude, affects \(|\psi|\). The
first-Born intensity carries an additional \(a^2\) term that has no physical
counterpart. For a specimen that is predominantly a phase object (ice,
protein, or any other weakly absorbing material), \(a\) dominates \(b\): at low spatial frequency
the Fresnel propagator is close to a real, unit-magnitude filter
(\(F_z(k)\approx 1\) as \(k\to0\)), so most of \(\Theta\)'s power lands
in the real part, and only the higher-frequency content that diffracts
leaks into \(b\).

![Standard deviation of Re(Θ) and Im(Θ) vs. thickness, for a RandomIcemaker ice slab. Re(Θ) dominates Im(Θ) at every thickness tested, by roughly 50x at the thinnest slab and still 2.6x at the thickest.](../../assets/images/scattering-theta-real-imag-split.png){ width="600" }
///caption
Standard deviation of Re(Θ) and Im(Θ) vs. thickness, for a RandomIcemaker ice slab. Re(Θ) dominates Im(Θ) at every thickness tested, by roughly 50x at the thinnest slab and still 2.6x at the thickest.
///

![Correlation of each mode's intensity pattern with multislice's true pattern, vs. thickness. rytov stays at 1.000 throughout; firstborn and kinematic sit near zero across the entire range, including the thinnest specimen tested.](../../assets/images/scattering-pattern-correlation-vs-thickness.png){ width="600" }
///caption
Correlation of each mode's intensity pattern with multislice's true pattern, vs. thickness. rytov stays at 1.000 throughout; firstborn and kinematic sit near zero across the entire range, including the thinnest specimen tested.
///

At every thickness tested here, including the thinnest, the \(a^2\) term
dominates the intensity fluctuation of `firstborn` over the physical
\(-2b\) term. Its pattern correlation with `multislice` never exceeds
\({\approx}0.02\) and is negative at some thicknesses. The same loss of
correlation appears on a protein potential, myoglobin (PDB `1mbo`; Phillips
1980), where it falls from \({\approx}0.9\) at the thinnest slice to
\({\approx}0\) at full depth. Averaged over the image, the excess
\(a^2+b^2 = |\Theta|^2\) is also the mean-intensity bias in [Accuracy vs.
thickness](#accuracy-vs-thickness) below. [Kinematic](#kinematic) has the
same error because it also combines slices by addition; its per-slice
amplitude is exact.

## Projection

The thin-specimen limit (Kirkland 2010, Ch. 5) sums the potential over Z
and applies a single transmission function with no propagation step,

\[
\psi = \exp\!\left(i\sigma\Delta z \sum_{z} V_z\right)
\]

`scattering_model="ctf"` returns the same sum as a real-valued projected
potential, \(2\sigma\Delta z \sum_z V_z\), without the complex exponential.
It feeds the linear (weak-phase-object) image model described in
[Aberrations](../aberrations.md#phase-shift-and-amplitude-contrast), which
the imaging objects select whenever `scattering_model="ctf"`.

## Accuracy vs. thickness

The metric plotted below is the mean absolute error in exit-wave
intensity against `multislice`, normalized by `multislice`'s own mean
intensity:

\[
E \;=\; \frac{\big\langle\,\lvert I_{\mathrm{model}} - I_{\mathrm{multislice}}\rvert\,\big\rangle}{\langle I_{\mathrm{multislice}}\rangle},
\qquad I = |\psi|^2,
\]

using the same `RandomIcemaker` ice slab, 300 kV, sweep as [Rytov's
accuracy figure](rytov.md#accuracy-vs-thickness):

![Relative error in exit-wave intensity vs. multislice, as a function of ice thickness, for first Born, kinematic, and projection (highlighted) against Rytov (faint, for context).](../../assets/images/scattering-accuracy-vs-thickness-other-modes.png){ width="600" }
///caption
Relative error in exit-wave intensity vs. multislice, as a function of ice thickness, for first Born, kinematic, and projection (highlighted) against Rytov (faint, for context).
///

`projection` has a lower \(E\) than `firstborn` and `kinematic`, for a
reason unrelated to how well it represents thickness. Write
\(I_{\mathrm{model}} - I_{\mathrm{multislice}} = \beta + d(x,y)\), where
\(\beta = \langle I_{\mathrm{model}}\rangle - \langle
I_{\mathrm{multislice}}\rangle\) is the mean-intensity bias and \(d\) the
zero-mean remainder. For `firstborn` and `kinematic`, \(|\beta|\) exceeds
the spread of \(d\) at every ice thickness tested (by a factor of 1.5 at
32 Å, growing to 5.2 at 320 Å), so \(E \approx |\beta|\) and the figure is
close to a rescaled plot of the mean-intensity bias below. The bias of
`projection` is exactly 0 at every thickness, because its exit wave has unit
modulus at `alpha=0`, so its \(E\) measures only the contrast of the
`multislice` intensity itself.

![Mean exit-wave intensity vs. thickness, per model. A properly normalized exit wave conserves total intensity (multislice and projection stay pinned to 1.0); firstborn and kinematic drift up to +39% by 320 Å.](../../assets/images/scattering-mean-intensity-vs-thickness.png){ width="600" }
///caption
Mean exit-wave intensity vs. thickness, per model. A properly normalized exit wave conserves total intensity (multislice and projection stay pinned to 1.0); firstborn and kinematic drift up to +39% by 320 Å.
///

![Exit-wave intensity maps at 320 Å, side by side. multislice and rytov show fine, correlated speckle; firstborn is a different, coarser pattern riding on a strongly biased mean; projection is exactly flat.](../../assets/images/scattering-mode-intensity-maps.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Exit-wave intensity maps at 320 Å, side by side. multislice and rytov show fine, correlated speckle; firstborn is a different, coarser pattern riding on a strongly biased mean; projection is exactly flat.
///

Neither curve measures the fidelity of the spatial pattern, which the
[pattern correlation figure](#where-the-linearization-breaks-down) above
shows and where only `rytov` follows `multislice`. A low \(E\) for
`projection` therefore does not make it a substitute for `multislice`: its
exit-wave intensity carries no spatial structure, and its \(E\) stays small
only while the contrast of the true exit-wave intensity is small. The gap
between `projection` and `firstborn` depends on the specimen: roughly 10x on
this ice slab at 320 Å, and roughly 3x for a single-particle protein a few
tens of Å deep, where the accumulated phase and the first-Born bias are
smaller. On this sweep `rytov` has the smallest error at every thickness; at
320 Å it is 0.1%, a factor of about 30 below `projection` and about 300 below
`firstborn` and `kinematic`, and the margin widens for thinner slabs
([Rytov](rytov.md#accuracy-vs-thickness)).

## References

- Born, M. (1926). Quantenmechanik der Stoßvorgänge. *Zeitschrift für
  Physik*, 38(11–12), 803–827.
  [doi:10.1007/BF01397184](https://doi.org/10.1007/BF01397184)
- Kirkland, E. J. (2010). *Advanced computing in electron microscopy* (2nd
  ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
  Ch. 5–6 (weak phase object and projection approximations).
- Phillips, S. E. V. (1980). Structure and refinement of oxymyoglobin at
  1.6 Å resolution. *Journal of Molecular Biology*, 142(4), 531–554.
  [doi:10.1016/0022-2836(80)90262-4](https://doi.org/10.1016/0022-2836(80)90262-4)
