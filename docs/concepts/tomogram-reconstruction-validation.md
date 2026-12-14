# Validation of tomogram reconstruction

This page collects the measurements behind the defaults of
`specter reconstruct tomogram`: the tests that replace the single-particle
half-map comparison, the comparison of forward models through the defocus
each voxel's position implies, and the agreement of a strip-wise solve with a
single solve. [Reconstruct a tomogram](../user-guide/tomogram-reconstruction.md)
describes the command.

## Tests on an experimental series

A tomogram has no independent half-set of particles, so the tests below
replace the single-particle half-map comparison. All were run on an
experimental series, TS_69_2 of the phantom dataset of Peck et al. (2025):
31 tilts over ±45°, reconstructed at 10 Å per voxel with its deposited
alignment and defocus values. The same tests were applied to AreTomo3
(Zheng et al. 2022; Peck et al. 2026), run on the same binned images with
the same alignment and without its denoiser.

**Half-dose cross-validation.** Sum the odd and the even movie frames of
every tilt into two series with the same signal and independent noise. Fit
one, predict the other (`predict_tilt_series`), and score the prediction by
the Fourier ring correlation with the images it did not see. This selects
the prior's weight: on TS_69_2 the correlation at 400 to 150 Å peaked at
0.48 for `tv_weight` between 0.2 and 0.3, against 0.44 for the best
`smoothness`, and fell on either side. The chi-squared of the same
prediction rejects a weight that is too small but is nearly flat near the
optimum.

**Withheld tilts.** Fit all but the highest tilts and predict those. The
withheld images sample frequencies the fitted ones do not, so this tests
what the reconstruction holds in the missing wedge, which cross-validation
at the fitted tilts cannot see. On TS_69_2, fitting ±39° and predicting ±42°
and ±45°:

| Reconstruction | FRC 400–150 Å | FRC 150–80 Å | FRC 80–50 Å |
| --- | --- | --- | --- |
| AreTomo3, weighted backprojection | 0.36 | 0.08 | 0.04 |
| AreTomo3, SART | 0.36 | 0.12 | 0.07 |
| `smoothness` | 0.39 | 0.12 | 0.09 |
| AreTomo3 weighted backprojection, total-variation denoised afterwards | 0.48 | 0.22 | 0.12 |
| `tv_weight` | 0.54 | 0.24 | 0.15 |

The fourth row is the AreTomo3 volume reweighted radially to the amplitude
spectrum of the `smoothness` reconstruction and then denoised with the same
total-variation penalty, at the best of four weights.

**Known particles.** Where a tomogram holds annotated particles, their mean
subvolume, taken without rotating them, is elongated along the beam by the
missing wedge, and its peak height over the background measures how well
the particles stand out. For the 33 annotated ribosomes of TS_69_2:

| Reconstruction | Peak z-score | Height along the beam |
| --- | --- | --- |
| AreTomo3 weighted backprojection, reweighted | 6.1 | 300 Å |
| AreTomo3, SART | 6.2 | 300 Å |
| `smoothness` | 5.2 | not measured |
| AreTomo3 weighted backprojection, total-variation denoised afterwards | 6.4 | 300 Å |
| `tv_weight` | 10.6 | 260 Å |

The ratio of the mean subvolume's width along the beam to its width across
it was 1.51 in the deposited weighted backprojection, 1.43 with `smoothness`
and 1.27 with `tv_weight`.

These tests place the two priors differently against the conventional
reconstructions. The `smoothness` reconstruction is equivalent to a weighted
backprojection with a different radial amplitude filter. Its amplitude
spectrum is 8.4, 2.6, 1.4, 1.0 and 0.7 times that of the AreTomo3 weighted
backprojection at 400 to 150 Å, 150 to 80 Å, 80 to 50 Å, 50 to 30 Å and 30 to
20 Å, because the fit undoes the suppression of low frequencies by the ramp
filter and the transfer function, and a backprojection reweighted to that
spectrum looks the same and separates the particles at least as well. On
withheld tilts it is level with AreTomo3's SART. Its higher visual contrast
is therefore the effect of a filter and carries no additional information. The `tv_weight`
reconstruction differs in substance: total-variation denoising applied to a
finished backprojection recovers most of its gain on withheld tilts, but
neither its particle contrast nor its reduced elongation.

The Fourier shell correlation between reconstructions of the two half-dose
series is also available, and on TS_69_2 it was 0.41 against 0.33 at 400 to
150 Å for the two priors. It measures reproducibility, and a prior raises it
by suppressing noise whether or not what remains is right, so it does not
rank priors on its own. The [Limitations](../user-guide/tomogram-reconstruction.md#limitations) of the guide state what
cross-validation at the fitted tilts does not test.

## Depth-dependent defocus

A model sampled on the surface gives every voxel the defocus of its own
position, across a tilted field as well as through the depth, from one
defocus per tilt and the defocus hand. Patch-wise CTF correction, as AreTomo3
applies it, divides each tilt image into tiles and gives each the defocus of
its distance from the tilt axis; it corrects the gradient across the field
and not the one through the depth. The two were compared on the same solver,
prior and data, with three models besides Rytov:

- the flat CTF model with one defocus per image;
- a patch-wise flat model, whose defocus is constant over strips parallel to
  the tilt axis as wide as AreTomo3's tiles (256 pixels of the raw tilt
  series), each strip at the defocus of the specimen's mid-plane at its
  centre, joined by cosine cross-fades;
- the same with strips one pixel wide, which follows the gradient across the
  field continuously and has no depth.

The patch-wise model reproduced the flat model exactly with one strip, and
strips of half and twice AreTomo3's width changed its score by at most 0.6%
of the correlation.

**Full field of TS_69_2, about 100 nm thick.** A covering volume of
368 × 2360 × 1416 voxels at 5 Å per voxel, solved in seven strips
([Solving in strips](../user-guide/tomogram-reconstruction.md#solving-in-strips)) with `smoothness=3` for 20
iterations. Each half-dose series was fitted and scored against the other,
here also under Rytov with the wrong defocus hand and under the projection
model, which is nonlinear in the phase and has no depth. The first table gives the cross-validated Fourier ring correlation over the
whole field and over the third of the field farthest from the tilt axis (210
to 315 nm from it).

| Field | Model | 150–80 Å | 80–50 Å | 50–30 Å | 30–20 Å | 20–14 Å | 14–10 Å |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Whole | Rytov, correct hand | 0.1907 | 0.1686 | 0.1515 | 0.0693 | 0.0287 | 0.0208 |
| Whole | Flat CTF | 0.1910 | 0.1688 | 0.1518 | 0.0695 | 0.0285 | 0.0205 |
| Whole | Projection | 0.1906 | 0.1684 | 0.1515 | 0.0693 | 0.0284 | 0.0205 |
| Whole | Rytov, wrong hand | 0.1903 | 0.1680 | 0.1513 | 0.0692 | 0.0277 | 0.0193 |
| Farthest third | Rytov, correct hand | 0.1845 | 0.1631 | 0.1415 | 0.0645 | 0.0284 | 0.0201 |
| Farthest third | Flat CTF | 0.1845 | 0.1629 | 0.1411 | 0.0640 | 0.0269 | 0.0164 |
| Farthest third | Projection | 0.1841 | 0.1627 | 0.1409 | 0.0639 | 0.0268 | 0.0164 |
| Farthest third | Rytov, wrong hand | 0.1828 | 0.1607 | 0.1400 | 0.0624 | 0.0231 | 0.0140 |

The differences from the flat model, as a percentage of its correlation,
with 95% intervals from a bootstrap over the 31 tilts:

| Field | Model | 150–80 Å | 30–20 Å | 20–14 Å | 14–10 Å |
| --- | --- | --- | --- | --- | --- |
| Whole | Rytov, correct hand | −0.2 (−0.2, −0.1) | −0.3 (−0.4, −0.2) | +0.7 (+0.2, +1.4) | +1.4 (+0.3, +2.5) |
| Whole | Rytov, wrong hand | −0.4 (−0.4, −0.3) | −0.4 (−0.6, −0.3) | −3.0 (−4.0, −2.0) | −5.8 (−7.8, −4.1) |
| Farthest third | Rytov, correct hand | −0.0 (−0.4, +0.4) | +0.8 (+0.1, +1.6) | +5.7 (+2.2, +9.8) | +22.2 (+12.5, +34.3) |
| Farthest third | Rytov, wrong hand | −0.9 (−1.5, −0.5) | −2.5 (−3.7, −1.5) | −14.2 (−19.9, −9.1) | −14.7 (−22.2, −7.4) |

With the correct hand the position-dependent defocus is measurable at 5 Å
per voxel. It raises the correlation at 14 to 10 Å by 22% in the third of
the field farthest from the tilt axis and by 9.5% in the middle third
(+4.8% to +15.2%), and changes nothing in the third nearest the axis
(−0.7%, with an interval of −1.6% to +0.1%). Over the whole field the gain
is 1.4%. With the wrong hand Rytov is below the flat model in every band.
The projection model stays within 0.4% of the flat model in every band and
region, so the gain does not come from the nonlinearity of the phase.
The patch-wise model recovers all of this gain: it scores +22.7% above the
flat model in the farthest third (+12.4% to +35.3%), and Rytov scores 1.0%
below it over the whole field (−1.5% to −0.5%). On a specimen this thin the
gain is the gradient across the field, which patch-wise correction captures.

**EMPIAR-10988, cryo-FIB lamellae 230 to 307 nm thick.** Three tilt series
of *Schizosaccharomyces pombe* lamellae imaged with defocus only, from the
dataset of de Teresa-Trueba et al. (2023), with the alignment deposited
there and the defocus of each tilt fitted with IMOD's ctfplotter (Xiong et
al. 2009). The
thickness of each lamella was measured normal to its plane in the deposited
reconstruction. A covering volume of a 1.3 µm field at 5 Å per voxel holds
about 10¹⁰ voxels, so each series was fitted as 256 nm sub-fields spaced
across the width of the field, each with the defocus of its own centre, at
`smoothness=0.3`; the dose per pixel is about a ninth of TS_69_2's. The data
choose the same hand as TS_69_2. The table gives Rytov's difference from the
patch-wise model at 14 to 10 Å, as a percentage of the patch-wise model's
correlation, with 95% bootstrap intervals over the tilts.

| Series | Thickness | Whole field | Third nearest the axis | Farthest third |
| --- | --- | --- | --- | --- |
| TS_034 | 230 nm | +2.1 (+1.6, +2.7) | +2.3 (+1.4, +3.1) | +1.1 (+0.1, +2.2) |
| TS_028 | 256 nm | +3.1 (+2.7, +3.6) | +3.3 (+2.1, +4.5) | +4.3 (+2.0, +6.6) |
| TS_045 | 307 nm | +3.3 (+2.6, +4.1) | +3.5 (+1.7, +5.5) | +2.3 (+0.0, +4.6) |
| TS_69_2 of 10440 | about 100 nm | −1.0 (−1.5, −0.5) | −0.5 (−1.3, +0.3) | −0.4 (−1.2, +0.5) |

On the lamellae Rytov scores above the patch-wise model by a similar amount
in every region, including the third nearest the tilt axis, where the
patch-wise model is no better than one defocus per image. This is the
defocus through the specimen's depth. It depends on the hand: on TS_028,
near the axis, Rytov with the wrong hand scores +0.5% above the flat model
(−0.8% to +1.7%), against +3.4% with the correct hand. At 20 to 14 Å the
difference from the patch-wise model is +0.3% to +1.4%, and at 30 Å and
coarser all models agree within 0.4%. The pixel-wide-strip model scores
within 0.3% of the patch-wise model everywhere, so the result does not
depend on the width of the patches. Rytov's difference from the patch-wise
model also contains Rytov's own departures from the linear model, which on TS_69_2 net
to about −1% at 14 to 10 Å, so the depth term alone may be up to 1% larger.

AreTomo3's weighted backprojection of the same half-dose series, with its
tilt-strip CTF correction, was scored by the same judge: registered to the
SPECTER volume, re-projected through the flat forward model, and compared
with the other half's images. It reached 0.165, 0.140 and 0.128 at 150 to
80 Å, 80 to 50 Å and 50 to 30 Å over the whole field, against 0.190, 0.169
and 0.152 for the flat SPECTER fit. Below 30 Å the comparison is not valid.
The re-projected AreTomo3 volume correlates with the very images it was
built from at only 0.53, 0.11 and 0.02 at 30 to 20 Å, 20 to 14 Å and 14 to
10 Å, where the SPECTER prediction correlates with its own input at 0.72 to
0.75. The two volumes are therefore not on a common footing there, and the
position-dependent CTF handling of the two programs cannot be ranked by
this test.

An average of the 96 annotated ribosomes of one series of the phantom
dataset of Peck et al. (2025), formed directly from the tilt images with the
deposited poses, reached about 20 Å with either model.

## Strips against a single solve

Agreement with a single solve was measured on TS_69_2 at 10 Å, a volume
small enough to solve whole, in three strips. With `tv_weight=0.25` (200
iterations), where two runs of the single solve agree to 0.1%, the stitched
volume differed from the single solve by 1% to 3% of its root-mean-square
value in the strips' interiors and by 1% to 7% inside the cross-fades,
depending on the resolution band; the images predicted from the two volumes
differed by at most 0.5% of their contrast away from the seams and by at
most 1.7% on them. With `smoothness=3` (20 iterations), where two runs
agree to 0.3% of the volume and 0.03% of the predicted contrast, the
stitched volume differed from the single solve by 5% to 10% in the
interiors and by 2% to 11% inside the cross-fades, and the predicted images
by 1.5% to 2.3% away from the seams and by 0.6% to 3.3% on them, the largest
value at 400 to 150 Å. The cross-validated correlations of the stitched and
the single solve agreed to four decimal places in every band. A stronger
prior couples the strips over a longer distance: with `smoothness=30` the
predicted images differed by 22% on the seams at 400 to 150 Å and by at most
4% elsewhere.

## Limitations

The patch-wise model that stands in for AreTomo3's correction uses strips
parallel to the tilt axis on a grid anchored at the axis, where AreTomo3 uses
square tiles, and it runs inside SPECTER's solver rather than as a
deconvolution before backprojection. The gain from the depth term was
measured on three lamellae, each as sub-fields of its field rather than one
volume.

The comparisons with AreTomo3 were made on one series, at 10 Å and 5 Å per
voxel. AreTomo3's own half-set correlation could not serve as a judge of
its CTF-corrected reconstruction below 20 Å: its two half-dose volumes
correlated more strongly at 14 to 10 Å (0.13) than at 30 to 20 Å (0.10),
which a specimen signal does not do.

## References

- de Teresa-Trueba, I., Goetz, S. K., Mattausch, A., Stojanovska, F.,
  Zimmerli, C. E., Toro-Nahuelpan, M., et al. (2023). Convolutional networks
  for supervised mining of molecular patterns within cellular context.
  *Nature Methods*, 20(2), 284–294.
  [doi:10.1038/s41592-022-01746-2](https://doi.org/10.1038/s41592-022-01746-2)
- Peck, A., Yu, Y., Paraan, M., Kimanius, D., Ermel, U. H., Hutchings, J.,
  et al. (2026). AreTomoLive: automated reconstruction of comprehensively
  corrected and denoised cryo-electron tomograms in real time and at high
  throughput. *Nature Methods*, 23(6), 1121–1125.
  [doi:10.1038/s41592-026-03093-y](https://doi.org/10.1038/s41592-026-03093-y)
  (Describes AreTomo3.)
- Peck, A., Yu, Y., Schwartz, J., Cheng, A., Ermel, U. H., Hutchings, J.,
  et al. (2025). A realistic phantom dataset for benchmarking cryo-ET data
  annotation. *Nature Methods*, 22(9), 1819–1823.
  [doi:10.1038/s41592-025-02800-5](https://doi.org/10.1038/s41592-025-02800-5)
- Xiong, Q., Morphew, M. K., Schwartz, C. L., Hoenger, A. H., & Mastronarde,
  D. N. (2009). CTF determination and correction for low dose tomographic
  tilt series. *Journal of Structural Biology*, 168(3), 378–387.
  [doi:10.1016/j.jsb.2009.08.016](https://doi.org/10.1016/j.jsb.2009.08.016)
- Zheng, S., Wolff, G., Greenan, G., Chen, Z., Faas, F. G. A., Bárcena, M.,
  Koster, A. J., Cheng, Y., & Agard, D. A. (2022). AreTomo: An integrated
  software package for automated marker-free, motion-corrected
  cryo-electron tomographic alignment and reconstruction. *Journal of
  Structural Biology: X*, 6, 100068.
  [doi:10.1016/j.yjsbx.2022.100068](https://doi.org/10.1016/j.yjsbx.2022.100068)
