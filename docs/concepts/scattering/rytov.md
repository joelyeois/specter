# Rytov

`scattering_model="rytov"` computes the exit wave as a single exponentiated
sum over all Z-slices in place of a sequential slice-by-slice recursion.
It is the default propagation model of both reconstruction commands,
`specter reconstruct particles` and `specter reconstruct tomogram`. The
simulation commands default to [`multislice`](multislice.md) and do not
offer `rytov`; in simulation it is available from Python through
`Propagation(scattering_model="rytov")`.

!!! example "In code"
    This page is the theory behind [Scattering](../../walkthrough/scattering.md#propagation-models) and [Reconstruction](../../walkthrough/reconstruction.md), which show it step by step with code and figures.

!!! info "Source"
    `Scattering.rytov`, `IterativeScattering.rytov` and
    `scattering.surface_slice_sum`.
    `docs-figures/scattering_accuracy.py` produces the figures.

## The exponentiated Born series

Rytov Fresnel-propagates each slice's contribution to the exit plane,
accumulates it in the phase, and exponentiates the sum once at the end:

\[
\psi = \exp\!\left(i\sigma\,\Delta z\sum_{z} \mathcal{F}^{-1}\!\big[\mathcal{F}[V_z]\cdot F_z\big]\right)
\]

where \(F_z\) is the same Fresnel propagator as
[multislice](multislice.md#the-recursion), evaluated at the distance from
slice \(z\) to the exit plane rather than a single slice thickness. This
is the Rytov approximation (Keller 1969; Devaney 1981), in the slice-wise
form derived by Yeo & Loh (2026): the exponentiated first Born series. Expanding
the exponential to first order recovers
[`firstborn`](other-modes.md#first-born) exactly, so Rytov and first Born
agree wherever the linearization is valid and diverge only once the
per-slice phase \(\sigma\,\Delta z\,V_z\) is no longer small.

## Independence of the slice contributions { #a-sum-not-a-recursion }

In multislice, the wave entering slice \(i\) is the propagated wave from
every previous slice, \(\psi_i^{\,\mathrm{post}} = t_i\,\psi_{i-1}\), so the
recursion runs sequentially. In the Rytov sum each slice's contribution is
independent of every other until the final exponentiation. The sum can
therefore be evaluated in one batched transform, and it depends on the volume
only through its 3D Fourier transform sampled on the Ewald surface of the
pose. Both reconstructors evaluate it that way, through `surface_slice_sum`
([Implementations](index.md#scattering-vs-iterativescattering)), which
applies each pose without rotating or interpolating the volume and carries
gradients to the map, the rotation and the shift. The cost of a forward and
backward pass is then independent of the number of slices traversed, where a
differentiated multislice recursion stores or recomputes one activation per
slice.

## Accuracy vs. thickness

The tradeoff is accuracy at large thickness: Rytov has no per-slice
feedback, so it cannot represent multiple scattering the way multislice's
recursion can. The figure below sweeps specimen thickness for the same
`RandomIcemaker` ice slab used in the [multislice
page](multislice.md#watching-the-recursion-accumulate), measuring each
model's relative error in exit-wave intensity \(|\psi|^2\) against
`multislice` as the reference:

![Relative error in exit-wave intensity vs. multislice, as a function of ice thickness, for Rytov (highlighted) against the other three approximate modes (faint, for context).](../../assets/images/scattering-accuracy-vs-thickness-rytov.png){ width="600" }
///caption
Relative error in exit-wave intensity vs. multislice, as a function of ice thickness, for Rytov (highlighted) against the other three approximate modes (faint, for context).
///

Across this thickness range (up to 320 Å, spanning typical single-particle
ice thickness), Rytov's error is the smallest of the approximate models. At
320 Å it is 0.1%, a factor of about 30 below `projection` and about 300
below `firstborn` and `kinematic`, and the margin widens for thinner slabs.
The exponentiated form accounts for the difference: Rytov shares first Born's linear-in-slices
structure, but `firstborn` adds \(1\) to the accumulated phase \(\Theta\),
so its intensity carries a spurious \(|\Theta|^2\) that grows with
thickness, while Rytov exponentiates it, so \(|\psi|^2 = e^{-2\,\mathrm{Im}\,\Theta}\)
stays close to 1.

The Rytov mean intensity is not exactly conserved. Propagating each slice to
the exit plane gives its contribution an imaginary part, whose mean over the field is zero but
whose fluctuation raises the mean of \(e^{-2\,\mathrm{Im}\,\Theta}\) above
1, by an amount that grows with thickness. Over the 320 Å of the sweep
above it is barely visible in the mean intensity
([Other propagation modes](other-modes.md#accuracy-vs-thickness)). On a 6BDF particle (Campbell et al. 2015) in structured ice it is
1.7% at 500 Å, 3.3% at 1000 Å and 6.7% at 2000 Å, while multislice's mean
intensity stays at 1.000 and Rytov's intensity pattern still correlates
with multislice's at 0.979 or better
([Propagation models](../../walkthrough/scattering.md#propagation-models)).
The mean intensity of `firstborn` and `kinematic` drifts further at large
thickness, and the position of `projection` on this plot is explained in
[Other propagation modes](other-modes.md#accuracy-vs-thickness).

## References

- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Devaney, A. J. (1981). Inverse-scattering theory within the Rytov
  approximation. *Optics Letters*, 6(8), 374–376.
  [doi:10.1364/OL.6.000374](https://doi.org/10.1364/OL.6.000374)
- Keller, J. B. (1969). Accuracy and validity of the Born and Rytov
  approximations. *Journal of the Optical Society of America*, 59(8),
  1003–1004.
  [doi:10.1364/JOSA.59.001003](https://doi.org/10.1364/JOSA.59.001003)
- Yeo, J., & Loh, N. D. (2026). Pursuing the physics of cryo-EM image
  formation. In *Current approaches to cryo-electron microscopy* (Progress
  in Molecular Biology and Translational Science, pp. 41–69). Elsevier.
  [doi:10.1016/bs.pmbts.2026.05.001](https://doi.org/10.1016/bs.pmbts.2026.05.001)
