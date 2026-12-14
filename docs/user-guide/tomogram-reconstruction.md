# Reconstruct a tomogram

`specter reconstruct tomogram` and its Python counterpart,
`TomogramGhostbuster`, reconstruct a 3D scattering potential from a cryo-ET
tilt series with the forward model `specter simulate tiltseries` uses. They
take the tilt images, their poses and their defocus as given, and solve for
the volume. The command is also available as `specter ghostbuster tomogram`.

## Prerequisites

- A tilt series (`.mrc`/`.st`) of square images in electron counts, as a
  motion-corrected stack holds them. A stack normalized to zero mean and
  unit variance is read with `--image_units normalized`, which requires
  `--dose_per_tilt`.
- The AreTomo3 (Zheng et al. 2022) alignment of that series: the `.aln` file
  with the tilt angles, the tilt-axis angle and the shifts, and the per-tilt
  CTF file (`*_CTF.txt`), with one row per section of the stack.
- The pixel size of the stack and the thickness of the slab to reconstruct,
  both in Å.
- A CUDA GPU. One device holds a single solve of about 250 million voxels on
  a 46 GB card; larger volumes are solved in strips
  ([Solving in strips](#solving-in-strips)).

## Command line

```bash
specter reconstruct tomogram \
    --tilt_series_path TS_69_2.mrc --aln_path TS_69_2.aln --ctf_path TS_69_2_CTF.txt \
    --pixel_size 1.54 --voxel_size 10 --thickness 1840 --smoothness 3
```

The same settings can be kept in a file and run as
`specter reconstruct tomogram --config reconstruct_tomogram.toml`. The
`[data]` paths of `configs/reconstruct_tomogram.toml` in the repository are
placeholders and must be replaced. The command

1. keeps the sections the `.aln` file aligns, with their rows of the CTF file,
   and scales the `.aln` shifts from the pixel of its `RawSize` images to that
   of the stack;
2. flat-fields each tilt (`flat_field`, in Å) and Fourier-bins the series to
   `voxel_size`, rescaling counts by the pixel area so that the Poisson
   statistics are kept;
3. takes the defocus hand from the CTF file's `dfHand` column unless
   `defocus_hand` sets it ([Defocus hand](#defocus-hand));
4. turns the volume frame about z so that the tilt axis lies along x
   (`turn_to_tilt_axis`), and solves.

The run is numbered and tracked under
`[<project>/]tomogram_reconstructions/J00N/`. The directory holds
`volume.mrc`, the part of the volume under the images in the turned frame;
`metrics.json`, the solver's log; `params.json`, the settings of the solve;
and `job.json`, which records the configuration, the voxel size reached, the
hand used and the turn as `tilt_axis_turn_deg`. On TS_69_2 of CZII dataset
10440 (Peck et al. 2025) the full 630 nm field at 10 Å per voxel took one
minute on an NVIDIA L40. The volume agreed with a reconstruction of the same
series from independently prepared inputs to a correlation of 0.97 to 0.99
between 150 and 20 Å.

`--test_run true` fits images binned by `--bin_factor` (default 4) for a few
iterations and writes only `job.json`. It checks the inputs and the geometry
before a full run.

### Options

The command uses the full-batch conjugate-gradient solver with the Rytov
model and no oversampling.

| Flag | Default | Meaning |
|---|---|---|
| `--voxel_size` | the pixel size | Voxel size of the reconstruction in Å. The tilt series is Fourier-binned to it. |
| `--thickness` | required | Depth of the reconstructed slab in Å: the specimen's thickness plus a margin. |
| `--smoothness` | 1.0 | Weight of the quadratic gradient prior ([Priors](#priors)). A weight of 3 suited CZII 10440 at 10 Å per voxel, and 0.3 the lower-dose EMPIAR-10988 at 5 Å. |
| `--tv_weight` | 0.0 | Weight of the total-variation prior; 0 disables it. |
| `--iterations` | 100 | Maximum number of conjugate-gradient iterations. About 20 suffice with the quadratic prior alone; the total-variation prior needs 150 to 200. |
| `--defocus_hand` | `auto` | `auto` reads the hand from the CTF file; `negative` or `positive` sets it ([Defocus hand](#defocus-hand)). |
| `--dose_per_tilt` | unset | Dose per tilt in e⁻/Å². Unset, each tilt's dose is read from its own mean counts ([The volume](#the-volume)). |
| `--image_units` | `counts` | `normalized` for a stack with zero mean and unit variance per image. |
| `--flat_field` | 600 | Width in Å of the Gaussian each tilt is divided by, to remove uneven illumination. 0 disables it. It applies to `counts` only. |
| `--extend` | true | Reconstruct a volume wide enough to hold every ray that reaches the detector ([The volume](#the-volume)). |
| `--strips`, `--max_voxels` | 1, unset | Solve the volume in strips along the tilt axis ([Solving in strips](#solving-in-strips)). `--max_voxels` chooses the number of strips and overrides `--strips`. |
| `--device` | `cuda` | `cuda`, `cuda:<i>`, `cpu`, or a comma-separated list of GPU indices. Several devices take one strip each; without strips only the first device is used. |
| `--tilt_batch` | 8 | Tilts predicted per forward pass. Device memory grows with it and the result does not depend on it. |
| `--scattering_model` | `rytov` | `firstborn`, `projection` and `ctf` are the alternatives ([Forward model](#forward-model)). |
| `--voltage`, `--cs`, `--alpha` | 300 kV, 2.7 mm, 0.07 | Accelerating voltage, spherical aberration and amplitude contrast. |

The weight of a prior depends on the voxel size and the dose and is chosen
per dataset; see
[Choosing the weight](#choosing-the-weight-and-validating-the-result). The
[command reference](../api/cli/reconstruct.md) documents every field. The
[Python API](#python-api) also offers multislice, the Adam solver and a
starting volume.

## Forward model

The default model is Rytov, sampled on each tilt's Ewald surface. A
single-scatter exit wave is the unrotated volume's Fourier transform sampled
on a paraboloid, so a pose turns the paraboloid rather than the volume and
the whole tilt series is one non-uniform FFT
(`specter.scattering.surface_slice_sum`). Nothing is interpolated, an
arbitrary tilt-axis direction and per-tilt shifts cost nothing, and the
defocus of every voxel follows from its position along the beam, which
covers both the defocus gradient across a tilted field and the one through
the specimen's depth.

The choice of model was measured on a simulated specimen 180 nm thick,
sampled at 2.5 Å and imaged at 300 kV and 3 µm defocus, by predicting its
tilt images under each model and comparing them with multislice images of the
same volume.

| Model | Error in the predicted images, as a fraction of their power |
| --- | --- |
| Rytov | at most 0.8% in every band from 200 Å to 5 Å, untilted; multislice itself differs from it by at most 0.2% |
| Projection, CTF (flat Ewald sphere) | below 1.5% above 20 Å; 7% (untilted) to 13% (45°) at 14 to 10 Å; 26% to 50% at 10 to 7 Å |
| First Born | below 2% from 40 Å to 5 Å, untilted; 24% to 35% at 200 to 80 Å |

Multislice therefore adds nothing that this specimen's images can show, and
it is the one model the surface cannot represent: `scattering_model=
"multislice"` walks the tilted volume slice by slice, at a cost per tilt
comparable to the whole series on the surface. The flat models fail where the
defocus spread across the specimen becomes a phase error, below about 15 Å
for this thickness. The first Born model fails at low resolution, where the
term of the intensity that is quadratic in the phase is not small for a thick
slab.

In a reconstruction of the same specimen from noiseless images, the Rytov and
flat models agreed with the true volume equally above 20 Å, and Rytov reached
a Fourier shell correlation of 0.29 against 0.22 at 10 to 7 Å and 0.21 against
0.11 at 7 to 5 Å. With the shot noise of one tilt series (3.9 e⁻/Å² per tilt)
both were below 0.08 there.

On experimental data the models separate through the defocus each voxel's
position implies, and only at 20 Å and finer. The defocus gradient across a
tilted field is also what patch-wise CTF correction approximates, and a
patch-wise model recovers the same gain. Rytov adds the defocus through the
specimen's depth: 2.1% to 3.3% of the cross-validated correlation at 14 to
10 Å on cryo-FIB lamellae 230 to 307 nm thick, and nothing measurable on a
specimen about 100 nm thick. The measurements are given under
[Depth-dependent defocus](../concepts/tomogram-reconstruction-validation.md#depth-dependent-defocus).

## Defocus hand

A model that follows the defocus through the specimen has to know which way
the defocus runs with depth. A point of the specimen at height `z` in a
tilt's beam frame (the third coordinate of `Rᵀ r` for the pose `R` and the
volume point `r`) is imaged at defocus `Δf + z` under
`Propagation(ews_curvature_sign="negative")` and at `Δf − z` under
`"positive"`. Across a tilted field `z` grows with the distance from the tilt
axis, so the same sign decides on which side of the axis the defocus
increases. The sign is a property of the dataset's geometry: SPECTER's
simulators use `"negative"`, and TS_69_2 requires `"positive"`.

`TomogramGhostbuster` takes the sign as `defocus_hand`, which overrides the
one in `propagation`. Without it, a depth-aware model (every model except
`"projection"` and `"ctf"`) is run with `propagation`'s sign and a warning.
For a series aligned by AreTomo3 (Zheng et al. 2022; Peck et al. 2026),
`read_aretomo3_ctf` returns the CTF parameters and the hand from the last
column of the CTF file, `dfHand`, for poses read by `read_aretomo3_aln`:
`dfHand = −1` is `"positive"` and `dfHand = +1` is `"negative"`. The first
mapping was measured on TS_69_2, whose file records −1; the second is its
mirror image and has not been measured on a dataset.

The wrong hand is worse than no depth correction: over the full field of
TS_69_2 at 5 Å per voxel it scored below the flat model in every band
([Depth-dependent defocus](../concepts/tomogram-reconstruction-validation.md#depth-dependent-defocus)).

## The volume

A tilted beam passes through specimen beside the field of view. By default
(`extend=True`) the reconstructed volume is wide enough to hold every ray
that reaches the detector (`TomogramReconstructor.covering_shape`), and
`volume.mrc` holds its central part, under the images. The alternative,
`extend=False`, reconstructs a volume as wide as the images and masks the
loss to the strip of each tilt that the volume fully explains, which
discards up to half of the highest tilts. On a simulated 100 nm specimen the
covering volume raised the Fourier shell correlation with the true volume at
400 to 100 Å from 0.53 to 0.79.

The covering volume grows across the tilt axis only when that axis lies
along a volume axis. For a series whose axis is oblique in the image,
`specter.tilt.turn_to_tilt_axis` composes into the quaternions the in-plane
rotation `M` that brings the tilt axis onto a volume axis and returns its
angle. The reconstructed volume then holds the point `r` of the original
frame at `M r`.

The reconstructed potential is relative to the specimen's mean. A uniform
slab shifts the phase of the whole wave and leaves no contrast, so the mean
is not determined. With `--dose_per_tilt` unset (the default; `dose_per_angstrom` in the Python
API) each tilt's dose is read off its own mean counts, which needs no dose calibration and
makes the empty space around the volume stand for more of the same specimen
rather than for vacuum. Experimental images whose illumination is uneven
should be flat-fielded first, each divided by a heavily smoothed copy of
itself and multiplied by its mean.

## Priors

A tilt series holds fewer pixels than its tomogram holds voxels (about one
in fourteen for the covering volume above), so the data do not determine the
volume. Without a prior the fit continues until it has absorbed the shot
noise. Two priors are available, both on the volume's gradient
(`TomogramReconstructor.regularisation`):

- `smoothness` weights a quadratic penalty. It damps what the data do not
  determine and prefers no structure. On the simulated specimen it performed
  as a Wiener prior built from the true power spectrum did.
- `tv_weight` weights a total variation (Rudin et al. 1992) in the smooth
  form of Charbonnier et al. (1997): quadratic for gradients below
  `tv_delta` volts per voxel and linear above. It prefers compact objects in
  a flat solvent, which lets it restore part of the missing wedge.

On the simulated 100 nm specimen (5 Å voxels, 3.9 e⁻/Å² per tilt, ±45° in 3°
steps), scored against the true volume:

| Reconstruction | FSC 400–100 Å | FSC 100–40 Å | FSC in the missing wedge, 400–100 Å | Real-space correlation below 40 Å |
| --- | --- | --- | --- | --- |
| Weighted backprojection | 0.79 | 0.64 | 0.06 | 0.35 |
| Conjugate gradients, stopped early | 0.80 | 0.64 | 0.03 | 0.50 |
| `smoothness` | 0.79 | 0.65 | 0.04 | 0.58 |
| `tv_weight` | 0.89 | 0.74 | 0.69 | 0.74 |

The first two columns are measured over the frequencies the tilt range
samples and the third over those it does not.

The gain of the total-variation prior is confined to low resolution. On
TS_69_2 at 5 Å per voxel it predicted withheld tilts better than the
quadratic prior down to 50 Å, and it halved the half-dose cross-validated
correlation at 20 to 10 Å (0.016 and 0.010 at 20 to 14 Å and 14 to 10 Å,
against 0.030 and 0.020). The quadratic prior is the one to use where the
tomogram's high-resolution content matters.

## Choosing the weight and validating the result

A tomogram has no independent half-set of particles, so the weight of a
prior is chosen by half-dose cross-validation:

1. Sum the odd and the even movie frames of every tilt into two series with
   the same signal and independent noise.
2. Fit one series at each candidate weight.
3. Predict the other series from each fit (`predict_tilt_series`) and score
   the prediction by its Fourier ring correlation with the images it did
   not see.
4. Keep the weight with the highest correlation.

On TS_69_2 at 10 Å per voxel the correlation at 400 to 150 Å peaked at 0.48
for `tv_weight` between 0.2 and 0.3, against 0.44 for the best `smoothness`.
[Validation of tomogram reconstruction](../concepts/tomogram-reconstruction-validation.md)
gives this test in full, together with tests on withheld tilts and on
annotated particles, and the comparison with AreTomo3.

## Compute

The `"cg"` solver fits every tilt at once by preconditioned nonlinear
conjugate gradients (`solve_tilt_series`), on one device. A gradient over
the 31 tilts of TS_69_2 at 10 Å, a covering volume of 184 × 1200 × 736
voxels, takes about one second on an NVIDIA L40. With `smoothness` alone
the solve is preconditioned by the curvature of the data term and of the
prior per Fourier component, and 20 iterations take 50 s. After the first
iteration the objective is within 0.3% of its value after 20, and the solve
ends early once an iteration no longer lowers the objective by more than
its rounding error. With `tv_weight` it is not preconditioned, and
200 iterations take seven minutes at a peak of 19 GB of device memory.

`solver="adam"` takes `batchsize` tilts per step for `epochs`, as the
single-particle pipeline does, and is the only route for multislice.

### Solving in strips

One device holds the whole volume and two non-uniform FFT plans, which
bounds a single solve at about 250 million voxels on a 46 GB card. A
4096-pixel field at 5 Å per voxel is five times that. `strips=n`, or
`max_voxels=...`, divides the volume into overlapping strips along the tilt
axis and solves each as a problem of its own
(`solve_tilt_series_in_strips`); the volume itself stays on the CPU, and
with several devices (`run(device=[0, 1, 2, 3])`) the strips are solved one
per device at a time.

The division relies on the tilt axis lying along volume x or y
(`turn_to_tilt_axis`). A ray then keeps its coordinate along the axis at
every tilt, so a strip of the volume projects onto the same band of every
image, and neighbouring strips are coupled only through the distance the
transfer function displaces the image and through the prior. Each strip
takes the constant image shift that its centre implies and compares only the
pixels whose rays stay inside it, which form a slanted band when the tilt
axis is not along an image axis. The images are not resampled. Neighbours
overlap by twice the sum of three margins: a taper of 8 voxels at the
strip's face, twice the reach of the transfer function at the Nyquist
frequency (`λ k Δf`, 3 voxels at 10 Å and 10 voxels at 5 Å for 2 µm
defocus), and half of a cross-fade of at least 16 voxels. Strips are
cross-faded in the middle of the overlap, after each has been shifted by the
constant that makes its mean over the cross-fade equal its neighbour's,
since the data do not determine a strip's mean potential.
`predict_tilt_series` predicts images from a volume in the same strips, for
cross-validation.

Three strips cost about three times one solve on one device, since each
strip is predicted on a grid that holds the whole image: 125 s against 45 s
for 20 `smoothness` iterations at 10 Å, and 45 s on three devices. The full
field of TS_69_2 at 5 Å, a covering volume of 368 × 2360 × 1416 voxels
(1.23 × 10⁹), is solved in seven strips of 270 voxels. Twenty `smoothness`
iterations take 174 s per strip on an L40, 22 minutes for the volume on one
device, with 43 to 45 GB of the device in use. The agreement of a strip-wise
solve with a single solve is measured under
[Strips against a single solve](../concepts/tomogram-reconstruction-validation.md#strips-against-a-single-solve).

## Python API

```python
import torch
from specter.ghostbuster import TomogramGhostbuster
from specter.settings import Propagation
from specter.tilt import read_aretomo3_aln, read_aretomo3_ctf, turn_to_tilt_axis

quaternions, translations = read_aretomo3_aln("TS_01.aln", pixel_size=1.54)
quaternions, turn = turn_to_tilt_axis(quaternions)   # tilt axis along volume x
ctf_params, defocus_hand = read_aretomo3_ctf("TS_01_CTF.txt")
ctf_params["cs"] = torch.full_like(ctf_params["dfu"], 2.7e7)   # Å

pipeline = TomogramGhostbuster(
    "TS_01_bin6.mrc",              # tilt images in electron counts, (N, H, W)
    voxel_size=9.24,               # Å, of the images as loaded
    voltage=300.0,
    ctf_params=ctf_params,         # one entry per tilt
    quaternions=quaternions,
    translations=translations,
    nz=200,                        # slab thickness in voxels
    propagation=Propagation(scattering_model="rytov", alpha=0.07),
    defocus_hand=defocus_hand,
    tv_weight=0.25,
    iterations=200,
    run_dir="tomogram_run",
)
model = pipeline.run(device=0)
volume = model.field_volume()      # (nz, H, W), also written to volume.mrc
```

`quaternions` and `translations` are the poses `specter.imaging.Poses`
takes; `angles` with `TiltGeometry(tilt_axis=...)` replaces them for a series
whose tilt axis lies along an image axis. `ctf_params` follows the
single-particle convention: lengths in Å, `dfang` in degrees.
`turn_to_tilt_axis` and `defocus_hand` are described under
[The volume](#the-volume) and [Defocus hand](#defocus-hand).

## Limitations

The poses, shifts and defocus are held fixed; nothing refines them.

The defocus hand is not determined by the reconstruction and has to be
supplied per dataset ([Defocus hand](#defocus-hand)).

A strip-wise solve requires the tilt axis along a volume axis and a model
sampled on the surface, and supports neither a `kmask` nor a lateral taper.
It does not minimise the objective of the whole volume: each strip's prior
ends at its faces, and each strip settles the weakly constrained low
frequencies on its own.

Two runs of the same solve agree to rounding and not bit for bit, because
the forward model's rounding differs from run to run. Two identical
20-iteration `smoothness` solves of TS_69_2 at 10 Å differed by 0.3% of the
volume's root-mean-square value and by 0.03% of the contrast of the images
they predict.

Half-dose cross-validation at the fitted tilts does not test the
three-dimensional consistency of fine detail. Beyond the Crowther limit
(Crowther et al. 1970), about 60 Å for TS_69_2, neighbouring tilts no longer
overlap in Fourier space, so each image is fitted almost independently and
the score measures per-image denoising. A fit of TS_69_2 at 2.5 Å per voxel
with the sign of every shift reversed, which misaligns the tilts, scored
0.0151 against 0.0164 at 10 to 7 Å. Claims about detail finer than the
Crowther limit need withheld tilts or subtomogram averaging.

A volume wider than its images requires a model sampled on the surface.
Multislice reconstructs a volume as wide as the images, with the masked
loss.

The total-variation prior assumes compact objects in a flat solvent. It was
validated at 10 Å and 5 Å per voxel on a dilute specimen, where it also
leaves isolated single-voxel speckles in the solvent. Its behaviour on a
crowded cellular specimen is not established. Both priors leave the lowest
spatial frequencies, where the transfer function is weak, poorly
constrained.

The weight of a prior depends on the voxel size and the dose, so it has to
be chosen per dataset, by the cross-validation above. The values quoted here
are for the series described.

The surface samples frequencies inside the Nyquist sphere only, so the
corners of each image's spectrum, between the Nyquist frequency and √2 times
it, are predicted as zero.

## References

- Charbonnier, P., Blanc-Feraud, L., Aubert, G., & Barlaud, M. (1997).
  Deterministic edge-preserving regularization in computed imaging. *IEEE
  Transactions on Image Processing*, 6(2), 298–311.
  [doi:10.1109/83.551699](https://doi.org/10.1109/83.551699)
- Crowther, R. A., DeRosier, D. J., & Klug, A. (1970). The reconstruction
  of a three-dimensional structure from projections and its application to
  electron microscopy. *Proceedings of the Royal Society of London. A.
  Mathematical and Physical Sciences*, 317(1530), 319–340.
  [doi:10.1098/rspa.1970.0119](https://doi.org/10.1098/rspa.1970.0119)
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
- Rudin, L. I., Osher, S., & Fatemi, E. (1992). Nonlinear total variation
  based noise removal algorithms. *Physica D: Nonlinear Phenomena*, 60(1–4),
  259–268.
  [doi:10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- Zheng, S., Wolff, G., Greenan, G., Chen, Z., Faas, F. G. A., Bárcena, M.,
  Koster, A. J., Cheng, Y., & Agard, D. A. (2022). AreTomo: An integrated
  software package for automated marker-free, motion-corrected
  cryo-electron tomographic alignment and reconstruction. *Journal of
  Structural Biology: X*, 6, 100068.
  [doi:10.1016/j.yjsbx.2022.100068](https://doi.org/10.1016/j.yjsbx.2022.100068)
