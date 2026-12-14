# Multislice

`scattering_model="multislice"` is the default and most accurate
propagation model. It follows the multislice method of Cowley & Moodie
(1957), in the FFT formulation of Ishizuka & Uyeda (1977) as presented by
Kirkland (2010, Ch. 6): alternate multiplying the wave by each slice's
transmission function with propagating it a fixed distance (one voxel of
Z) via a Fresnel propagator, repeated once per Z-slice of the potential
volume.

!!! example "In code"
    This page is the theory behind [Scattering](../../walkthrough/scattering.md#oversampling) and [Tilt series](../../walkthrough/tilt-series.md), which show it step by step with code and figures.

!!! info "Source"
    `Scattering.multislice` / `IterativeScattering.multislice`.
    `docs-figures/scattering_accuracy.py` produces the figures,
    reproducing the same recursion `Scattering.multislice` runs internally
    (reading its registered Fresnel propagator and \(\sigma\) directly), so
    the traced intermediate states cannot drift from what the real
    implementation computes.

## The recursion

For slice index \(i\) with potential \(V_i\), the wave immediately after
transmission through that slice is

\[
\psi_i^{\,\mathrm{post}} = t_i \, \psi_{i-1}, \qquad
t_i = \exp\!\big(i\,\sigma\,\Delta z\, V_i\big)
\]

where \(\Delta z\) is the slice thickness (one voxel of a cubic grid
unless `slice_thickness` is set; see
[Slice thickness](#slice-thickness-slice_thickness)) and \(\sigma\) is the
[interaction parameter](index.md#two-numbers-set-the-whole-propagation-problem).
The form shown is for `alpha = 0`; amplitude contrast multiplies the exponent
by \(\sqrt{1-\alpha^2} + i\alpha\)
([Amplitude contrast](index.md#two-conventions-shared-by-every-model)).
The wave is then Fresnel-propagated one slice forward before the next
transmission:

\[
\psi_i = \mathcal{F}^{-1}\!\big[\mathcal{F}[\psi_i^{\,\mathrm{post}}]\cdot F\big],
\qquad
F(k) = \exp\!\big(-i\pi\lambda\,\Delta z\,k^2\big)
\]

\(F\) is the paraxial (small-angle) Fresnel propagator for one slice
thickness (`scattering.fresnel_propagator`). Its sign pairs with the
transmission function \(\exp(+i\sigma V)\) and with the defocus term of the
[transfer function](../aberrations.md#the-transfer-function): propagating a
wave a distance \(d\) downstream is equivalent to overfocusing it by \(d\).
\(F\) depends only on \(\lambda\), \(\Delta z\), and spatial
frequency \(k\), so `Scattering` computes it once at construction time and
reuses it for every slice and every particle in a batch. `Scattering`
starts the recursion at \(\psi_0 = t_0\) (a unit incident wave on the
first slice) and returns \(\psi_{n_z-1}\) after all \(n_z\) slices.

## Accumulation of contrast with depth { #watching-the-recursion-accumulate }

The figure below traces this recursion through a 320 Å-thick
`RandomIcemaker` vitreous-ice slab (2 Å pixels, 300 kV), showing the
exit-wave contrast \(\big||\psi|^2 - 1\big|\) (the deviation
of the intensity from its unit incident-wave baseline, which is what
varies pixel to pixel here) after 1, 40, 80, 120, and all 160
slices.

![Exit-wave contrast (the deviation of intensity from its unit baseline) through the multislice recursion, at five depths through a 320 Å ice slab. White = no deviation from the unit baseline; darker = larger deviation, in either direction.](../../assets/images/multislice-recursion-trace.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Exit-wave contrast (the deviation of intensity from its unit baseline) through the multislice recursion, at five depths through a 320 Å ice slab. White = no deviation from the unit baseline; darker = larger deviation, in either direction.
///

After a single slice the intensity is uniform: a thin phase object barely
perturbs \(|\psi|^2\), since a pure phase factor \(e^{i\phi}\) has unit
magnitude regardless of \(\phi\). Texture appears only after propagation
converts phase variation into amplitude variation (Fresnel diffraction),
and it grows with depth as more slices contribute scattered phase that
later propagation steps convert. A specimen thick enough for this conversion
to take place within it requires multislice in place of a single-step model.

## Grid aliasing: `oversample` and `klim`

Each slice's transmission-then-propagation step is a circular
(FFT-based) convolution on a fixed grid. The transmission function
\(t = e^{i\sigma V \Delta z}\) and the wave \(\psi\) each carry content up to
the grid's Nyquist frequency, so their product reaches twice it, and the
part above Nyquist wraps around instead of being lost. Because the
recursion reuses the same grid at every one of the potentially thousands
of slices in a thick specimen, this aliasing compounds slice over slice.

The default remedy is to refine the grid. With `oversample = 2`, the
default of `Propagation` and of every command (a `Scattering` or
`IterativeScattering` constructed directly defaults to 1), each slice is interpolated onto an xy grid
twice as fine before the exponential (Fourier zero-padding, which adds no
content) and the recursion runs there. The image is formed on that grid
as well: the transfer function is applied to the fine-grid exit wave, the
intensity \(|\psi|^2\) is taken there, and the detector samples the
intensity to the pixel grid with a band-limited crop. The intensity of a
band-limited wave has twice the wave's bandwidth, and in a thick specimen
it also carries cross terms between the scattering inside the pixel band
and the scattering above it, which a pixel integrates; forming
\(|\psi|^2\) on the pixel grid folds both. Measured on the 2000 Å case
against the fine-grid intensity, cropping the wave to the pixel grid first
left 1.2e-3 of the image power in error at low frequencies and 1.8e-2 near
Nyquist, the same size as the aliasing itself. The first-Born exit wave,
linear in the potential and so already band-limited to the volume grid, is
interpolated onto the image grid for the same reason. On the 2x grid the
product of transmission function and wave lies inside the Nyquist frequency,
and the result is converged: measured against a 4x reference on a 6BDF
particle (Campbell et al. 2015) at 1 Å/px, the 2x grid agrees to 3e-7 of the
scattered power, the float32 noise floor, with no band limit applied. On the volume's own grid
(`oversample = 1`) the wrapped content costs 0.2% of the scattered power
in thin ice and 1.1% in 2000 Å of ice, rising to 1.9% in the shells near
Nyquist and about 0.3% at low frequencies. The cost is roughly three times
the multislice time; no additional volume memory is used, since slices are
interpolated a chunk at a time.

`oversample` is the Fourier-space counterpart of `pad_fft`. Both give
the FFT headroom by zero-padding, in dual domains. `pad_fft` pads real
space (a wider frame at the same pixel size), which refines the
\(k\)-sampling, leaves the Nyquist frequency unchanged, and prevents the
wave from wrapping at the frame edge. `oversample` pads Fourier space (finer
pixels in the same frame), which raises the Nyquist frequency, leaves the
\(k\)-sampling unchanged, and prevents the product from wrapping at Nyquist.
The two settings are independent. The errors quoted above were measured with
`pad_fft` on. With `pad_fft` unset, a particle `Specimen` runs unpadded, a
tilt series runs padded, and a micrograph pads only under an ice profile that
varies across the field; the shipped `configs/particle.toml` sets
`pad_fft = true` explicitly.

`klim` is the band limit of Kirkland (2010): the outer fraction of
\(k\)-space is zeroed after every propagation step so that nothing wraps
into the retained band. Its cutoff is a fraction of the Nyquist frequency of
the grid the recursion runs on. The band limit removes scattering that is
physical, and in a thick specimen that scattering would have scattered again
into the low frequencies: cutting at 0.66 of Nyquist left ten times more
error at low frequencies than leaving the aliasing in place (2% of the
scattered power against 0.3%, at 2000 Å of ice), in addition to discarding
the band above the cut. `klim` is therefore `None` in every shipped config.

![Radial power spectrum of the exit wave with and without klim=0.66, at the full 320 Å slab thickness.](../../assets/images/multislice-klim-bandlimit.png){ width="600" }
///caption
Radial power spectrum of the exit wave with and without klim=0.66, at the full 320 Å slab thickness.
///

The same wrap occurs wherever a band-limited field is exponentiated.
`rytov` and `projection` are linear in the potential up to their one final
exponential, and that exponential aliases on the volume grid at the same
level as the whole multislice recursion: 1.2e-3 of the scattered power in
thin ice and 1.0e-2 in 2000 Å of ice, with the same frequency profile. Both
therefore take their exponential on the `oversample` grid as well, at the
cost of one fine-grid exponential per image rather than per slice. `firstborn`
and `ctf` are linear throughout and need nothing; `kinematic` exponentiates
each slice separately and its harmonics are hundreds of times smaller, so it
is left on the volume grid.

## Slice thickness: `slice_thickness`

By default each slice is one voxel thick, so \(\Delta z\) equals the voxel size and the
recursion takes one step per Z-voxel. `Propagation(slice_thickness=...)` (the
`slice_thickness` setting of `specter simulate particles`) takes thicker steps instead. The
thickness, in Å, is rounded to a whole number \(m\) of voxels; each group of \(m\) adjacent
voxel slices is replaced by its projected potential,

\[
t_j = \exp\!\Big(i\,\sigma\,\Delta z_0 \sum_{i \in \text{group } j} V_i\Big),
\]

with \(\Delta z_0\) the voxel size, and the wave is propagated by the group's full depth
\(m\,\Delta z_0\) after it. This is the slice construction of Kirkland (2010, Ch. 6), in which a
slice is a projection of the potential over its thickness. The last group of a volume whose
depth is not a multiple of \(m\) is thinner and is propagated by its own depth, and a uniform
absorption potential attenuates each slice in proportion to its depth, so the total
propagation distance and the total absorption are those of the voxel-thick recursion. The
setting applies to `Scattering`, which propagates particle stacks; `IterativeScattering`
(micrographs and tilt series) keeps one voxel per slice.

A thicker slice neglects the propagation inside the slice, so the image moves away from the
voxel-thick result. Measured on noise-free particle images (contrast transfer, detector
response and coincidence loss included) of the 70S ribosome at 0.731 Å per voxel in 1250 Å of
ice, and of the shipped 256-pixel particle at 1 Å per voxel, the RMS change grows about
linearly with the slice thickness, by 0.2–0.35% of the image's standard deviation per Å:
0.35% at 1.5 Å and 0.72% at 2.2 Å in the thick-ice case, 0.44% at 2 Å in the thin one. The
radially averaged power spectrum stays within 0.2% of the voxel-thick spectrum in every shell
to 0.9 of Nyquist at slices up to 3 Å, and the 3.7 Å ice ring changes by less than 0.05%. The
recursion takes \(m\) times fewer steps; in 1250 Å of ice, where the recursion dominates the
run, 2.2 Å slices make the forward model 1.7 times faster. In thin ice the other stages
dominate and the gain is small.

## Ewald sphere curvature and the traversal order

`ews_curvature_sign="negative"` (the default) walks the Z-slices in
order: the beam enters at slice 0 and leaves through the last slice, which
is therefore the face adjacent to the exit plane. `"positive"` reverses
the order, which changes the result because each slice propagates a
different net distance to the exit plane (DeRosier 2000; see
[Two conventions](index.md#two-conventions-shared-by-every-model)). The
`projection` model is unaffected, since a sum over slices is independent of
their order.

## `IterativeScattering` and tilted volumes

`TiltSeries` requires the exit wave along a beam direction that differs
from the volume's own Z axis. `IterativeScattering.multislice` implements
the recursion above, and obtains each Z-slice from
`VolumeRotator.sample_rotated_slices` under the requested affine pose
instead of indexing into `V`. Two further mechanisms apply:

- **`pad_fft`**, on by default for a tilt series, runs the entire
  recursion on a canvas padded by `fft_pad_margin` (32) pixels on each
  side, which sample the volume beyond the field and are zero where it ends.
  A tilt keeps that canvas through the transfer function, itself a circular
  convolution, and the detector crops the image to the field, so the CTF's
  delocalisation draws on what surrounds the field instead of wrapping the
  field's opposite edges into each other. The FFT treats
  the frame as periodic, and under tilt its two edges cross the slab at
  depths a frame width times \(\tan\theta\) apart, so an unpadded
  recursion joins a phase step there that every slice diffracts into both
  edges. The oversampled slice interpolation is periodic too, and rings
  from the same join. A laterally uniform slab at 60° images 16% off flat
  at the frame edge without the margin, 1.0% with 16 px and 0.3% with
  32 px, for 5–9% more time per tilt. The canvas is padded once before the
  recursion and cropped once after it, so that content propagating through
  the margin is retained at every intermediate step.
- **`checkpoint_chunks`** wraps groups of slices in
  `torch.utils.checkpoint`, trading one extra forward pass per chunk
  during backpropagation for activation memory that scales with the
  chunk size instead of the full slice count. It applies only when the
  recursion is differentiated.

## References

- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Cowley, J. M., & Moodie, A. F. (1957). The scattering of electrons by atoms
  and crystals. I. A new theoretical approach. *Acta Crystallographica*,
  10(10), 609–619.
  [doi:10.1107/S0365110X57002194](https://doi.org/10.1107/S0365110X57002194)
- DeRosier, D. J. (2000). Correction of high-resolution data for curvature of
  the Ewald sphere. *Ultramicroscopy*, 81(2), 83–98.
  [doi:10.1016/S0304-3991(99)00120-5](https://doi.org/10.1016/S0304-3991(99)00120-5)
- Ishizuka, K., & Uyeda, N. (1977). A new theoretical and practical approach
  to the multislice method. *Acta Crystallographica Section A*, 33(5),
  740–749.
  [doi:10.1107/S0567739477001879](https://doi.org/10.1107/S0567739477001879)
- Kirkland, E. J. (2010). *Advanced computing in electron microscopy* (2nd
  ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
  Ch. 6.
