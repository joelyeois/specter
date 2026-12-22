# Reconstruct a volume

`specter reconstruct particles` fits a 3D scattering potential to a stack of
experimental particle images through the forward model that
`specter simulate particles` uses. The poses and CTF parameters come from a
CryoSPARC (Punjani et al. 2017) refinement and are held fixed by default.
[Pipeline overview](../concepts/pipeline-overview.md) and
[Forward simulation](../concepts/forward-simulation.md) describe the model
that is fitted. The command is also available as
`specter ghostbuster particles`.

This page covers single-particle reconstruction. Tilt-series reconstruction
(`specter reconstruct tomogram`) is described in
[Reconstruct a tomogram](tomogram-reconstruction.md).

## Prerequisites

- A CryoSPARC particle `.cs` file from a refinement. It supplies the poses,
  the CTF parameters, the per-particle scale and the half-set labels of each
  particle. RELION `.star` files are not read by this command.
- The particle stack (`.mrc`/`.mrcs`) in the `.cs` file's row order: row *i*
  of the `.cs` file is slice *i* of the stack. A stack that the `.cs` file
  reports to be in another order is refused; see
  [Pairing rows to images](#pairing-rows-to-images).
- The total fluence of the dataset in e⁻/Å². It sets the Poisson statistics
  that weight the loss, so it must be the measured value.
- A CUDA GPU. `--device cpu` runs the same fit at 32-bit precision and is
  much slower.

## Basic usage

Three settings have no default and are required:

```bash
specter reconstruct particles \
    --cs_path particles.cs \
    --images_path particles.mrcs \
    --dose 40
```

The run reconstructs half-sets A and B independently, solves each to
convergence, and computes the Fourier shell correlation (FSC) between the two
half-maps. Every reconstruction is a tracked job: the files are written to
`reconstructions/J001/` (then `J002`, and so on) under the project root,
which is the nearest parent directory holding a `.specter` marker. On first
use the command offers to create the marker in the current directory. See
[Outputs](#outputs) for the files and [Manage jobs](jobs.md) for the
directory layout.

The same settings can be kept in a TOML file. `configs/reconstruct.toml` in
the repository lists every field; its `[data]` paths are placeholders and
must be replaced before the file runs:

```toml
[data]
cs_path = "path/to/particles.cs"
images_path = "path/to/particles.mrcs"
dose = 40.0
```

```bash
specter reconstruct particles --config reconstruct.toml --epochs 10
```

A flag given on the command line overrides the file. The
[command reference](../api/cli/reconstruct.md#specter-reconstruct-particles)
documents every field.

## Checking a run first

`--test_run` fits one epoch on images binned by `--bin_factor` (default 8)
and stops:

```bash
specter reconstruct particles \
    --cs_path particles.cs --images_path particles.mrcs --dose 40 \
    --test_run true
```

It reads every `.cs` field, applies every physics setting and writes the
output layout of a full run, so a mistake in the inputs appears within
seconds. A gold-standard test run also performs one iteration of the
converged solve.

## Worked example

The run below reconstructs data whose answer is known.
`docs-figures/cli_guides/reconstruction.py` writes a 1000-row `.cs` from the
64-particle EMPIAR-11377 (Fromm et al. 2023) refinement in
`docs-figures/data/`, with random poses, defoci between 1 and 2 µm and the
rows assigned alternately to halves A and B. `specter simulate particles`
images 8B0X at those poses, and the shipped config reconstructs both halves
from the stack, with the rendered model as `--fsc_ref`:

```bash
--8<-- "docs-includes/cli-guides/reconstruction-simulate.txt"
```

```bash
--8<-- "docs-includes/cli-guides/reconstruction-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/reconstruction-run.txt"
--8<-- "docs-includes/cli-guides/reconstruction-result.txt"
```

![The model, the reconstruction, and their Fourier shell correlations.](../assets/images/cli-guides/reconstruction-gold-standard.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The model the stack was simulated from and the average of the two
half-maps, each projected along z, with the FSC curves up to the 5.85 Å
Nyquist frequency. After five epochs on 500 particles per half and the
converged solve, the half-maps correlate above 0.143 (Rosenthal & Henderson 2003) out to
Nyquist, so the `resolution_gold_standard` that `job.json` records is
`>Nyquist`, and the average of the halves correlates with the model to 0.5
at 5.8 Å.
///

The run above took 1 m 31 s on one GPU for 500 particles per half at a
128-voxel box.

## Outputs

A gold-standard run writes, into its job directory:

- `volume_A.mrc` / `volume_B.mrc`: the two half-map reconstructions. With
  the converged solve these are the unfiltered half-maps.
- `volume_A_filtered.mrc` / `volume_B_filtered.mrc`: the minimisers of the
  regularised loss, which are Wiener-filtered.
- `volume_A_adam.mrc` / `volume_B_adam.mrc`: the Adam stage's half-maps.
- `fsc_gold_standard_adam.png`: the half-map FSC of the Adam stage.
- `mask_auto.mrc`: the mask the SSNR was measured in, when `--fsc_mask` did
  not supply one.
- `epochs/<NNN>_A.mrc` / `epochs/<NNN>_B.mrc`: per-epoch snapshots of each
  half.
- `epochs/volume_<NNN>_A.png` / `epochs/volume_<NNN>_B.png`: a preview
  figure of each half's volume at every epoch, for checking progress without
  opening the `.mrc` files.
- `fsc_gold_standard.png`: the final half-map FSC, written once both
  halves finish, with the masked FSC drawn as well when there is a mask:
  the one the prior used, or `--fsc_mask` on the reconstruction's grid when
  `--solver adam`. `job.json` records both crossings
  (`resolution_gold_standard` and `resolution_gold_standard_masked`), which
  mask was used (`resolution_gold_standard_mask`), the masked crossing
  corrected by noise substitution (`resolution_gold_standard_corrected`) and
  the measurements of the mask's own correlation (`mask_check`). When the
  mask correlates the halves by itself the run warns that the FSC mask is
  too tight, and `fsc_gold_standard.png` draws the noise-substituted curve
  beside the masked one.
- `epochs/fsc_halfmap_<NNN>.png`: the half-map FSC after each epoch,
  computed by whichever half finishes that epoch second.
- `epochs/fsc_<NNN>_A.png` / `epochs/fsc_<NNN>_B.png`: per-epoch
  map-to-model FSC against `--fsc_ref`, when one is given.
- `fsc_A.png` / `fsc_B.png`: the map-to-model FSC of each final half-map,
  when `--fsc_ref` is given. A `--halfset all` run writes `fsc.png`.

`job.json` records four resolution numbers per epoch: map-to-model and
half-map, each masked and unmasked. The map-to-model entries require
`--fsc_ref`, and the masked entries require `--fsc_mask`; an entry whose
input is absent is omitted. A masked entry is also omitted when the binning
of a `--test_run` leaves the mask on a different grid from the volume. The
masked numbers are computed separately from the figures, which always
annotate the unmasked crossing.

## Choosing settings

| Setting | Default | When to change it |
|---|---|---|
| `--scattering_model` | `rytov` | `rytov` is the cheapest model that carries Ewald-sphere curvature, and the model runs once per particle per step. `multislice` adds multiple scattering at a higher cost per step. `ctf` is the linear weak-phase model on a flat Ewald sphere, which is a reconstruction without Ewald correction. `firstborn` and `projection` are also available. |
| `--epochs` | 5 | Passes of the Adam stage over each half. The converged solve that follows needs only a starting map, so more epochs are rarely required. |
| `--batchsize` | 3 | Particles per Adam step, over all devices. |
| `--solver` | `converged` | `adam` keeps the Adam maps and skips the converged solve. |
| `--symmetry` | none (C1) | The point group of the particle, for example `C3`, `D7` or `I1`. See [Symmetry](#symmetry). |
| `--ews_curvature_sign` | `negative` | A property of the instrument. Reconstruct a new dataset with both signs. See [Ewald-sphere curvature sign](#ewald-sphere-curvature-sign). |
| `--n_particles` | all | Reconstruct only the first N particles, for a quick trial. |
| `--image_units` | `normalized` | `counts` for a stack already in electrons per pixel. See [Image units](#image-units). |

The Adam stage is further controlled by `--lr` (0.1, the learning rate of the
volume), `--scheduler` (`LambdaLR`) and `--lr_decay` (0.1). Two settings
alter the forward model: `--alpha` overrides the amplitude contrast recorded
in the `.cs` file, and `--bfactor` applies an isotropic B-factor envelope in
Å².

## Image units

The forward model predicts electron counts per pixel, so the stack is
brought into those units before the fit. `--image_units` states what the
stack holds. The default, `normalized`, is a CryoSPARC or RELION stack with
zero mean and unit variance. Each image is first brought to the polarity the
detector recorded, by its `blob/sign` (−1, inverted contrast, when the `.cs`
file does not record one), and then mapped to counts as `sqrt(N) * x + N`,
where `N` is `dose` times the pixel area. `counts` is a stack already in
electrons per pixel, such as one written by `specter simulate particles`
with `normalize_particles = false`, and is used unchanged. The units are
never inferred from the image statistics, because the mean and variance of a
stack do not identify its units reliably.

## The gold-standard workflow

`--halfset gold` is the default. The run splits the particle stack into the
two halves labelled in the `.cs` file, reconstructs each independently, and
computes the FSC (Harauz & van Heel 1986) between the two half-maps, which
reports resolution without model bias (Henderson et al. 2012; Scheres & Chen
2012). `--halfset all` reconstructs every particle into a single volume,
and `--halfset A` or `--halfset B` reconstructs one half alone.

The two halves run as separate worker processes. When `--device` names at
least two devices, the halves run in parallel and divide the devices between
them: half A takes every other device starting with the first, and half B
the rest, so `--device 0,1` gives each half one GPU. An odd number of
devices gives A one more than B. A half given several devices runs both
stages data-parallel across them (see [Compute](#compute)). With one device
the halves run sequentially.

### The converged solve

A gold-standard run has two stages. The first fits each half with Adam for
`--epochs` passes over its particles. The second, selected by
`--solver converged` (the default), minimises the same image loss plus a
Wiener prior (Scheres 2012) by preconditioned conjugate gradients, starting
from the Adam map. The prior is built from the FSC of the two Adam half-maps
inside a mask, which is `--fsc_mask` when that map is on the reconstruction's
grid and otherwise a mask derived from the half-maps and written to
`mask_auto.mrc`. `--solver_iterations` (default 4) sets the number of
iterations, each costing about one Adam epoch. `--solver_batchsize` (default
`auto`) sets the number of particles per forward pass; it changes speed and
device memory, and the solution does not depend on it.

The written `volume_A.mrc` and `volume_B.mrc` are the unfiltered half-maps,
which is what an FSC and later sharpening expect.
[The converged solve](../concepts/reconstruction-solver.md) gives the
objective, the construction of the mask and the batch-size prediction.

### Sharing a reference between halves

`--fsc_ref` logs a map-to-model FSC against a known reference on every
epoch, for reporting only; the reconstruction never optimises against it.
`--cryosparc_ref` plots CryoSPARC's own reconstruction beside it and has an
effect only when `--fsc_ref` is given too. It accepts one path or a
comma-separated `"<A>,<B>"` pair. A gold-standard run reconstructs both
halves from one config, so the pair is required for each half to be plotted
against its matching CryoSPARC half-map. A single path is sufficient for
`--halfset A`, `B` or `all`.

### Reconstructing halves separately

The two halves can run as two separate commands. Passing the same `--job_id`
to a `--halfset A` call and a `--halfset B` call reconstructs them
independently into the same job directory, for example on different machines
or at different times:

```bash
specter reconstruct particles --config reconstruct.toml \
    --halfset A --job_id J004
specter reconstruct particles --config reconstruct.toml \
    --halfset B --job_id J004
```

The second call merges its entries into the `job.json` the first call
wrote, so `results` has the shape (`{"A": ..., "B": ..., "epochs": [...]}`)
of a single `--halfset gold` run. The converged solve runs only for
`--halfset gold`; see [Limitations](#limitations).

## Compute

`--device` accepts `cpu`, `cuda`, `cuda:N`, a bare GPU index, or a
comma-separated list (`0,1`), which trains and solves data-parallel across
the listed devices with one process per GPU. For a gold-standard run the
list is first divided between the two halves (see
[The gold-standard workflow](#the-gold-standard-workflow)), and each half is
data-parallel across its share.

`--batchsize` is the global batch: the particles in one optimisation step,
whatever the number of devices. With `--batchsize 256` on four GPUs, each
GPU takes 64 particles of every batch. The gradients are summed across the
devices before the optimiser steps, so N devices take the same steps on the
same particles as one device, up to floating-point rounding. A device whose
process ends early (an out-of-memory kill, or a failure while loading its
share) stops the run with an error naming the device.

`--micro_batchsize` bounds the device memory of one optimisation step
without changing the step: each batch passes through the forward model and
is backpropagated that many particles at a time, and the optimisers step
once on the accumulated gradient. The default, `auto`, predicts the largest
chunk that fits in device memory, so neither it nor `--solver_batchsize`
needs tuning; an integer fixes the chunk.
[The converged solve](../concepts/reconstruction-solver.md#memory-of-one-optimisation-step)
describes the prediction.

`--precision` sets the training precision (`16-mixed` by default, also
`bf16-mixed` or `32`, forced to `32` on the CPU). `--num_workers` sets the
number of dataloader worker processes and defaults to `0`, because the
particle images are already resident in memory.

Normalized particle stacks are converted to counts in bounded blocks,
reusing their private storage. The
[GPU comparison report](../assets/reconstruction-input-memory/report.md)
gives five-epoch timings, host and GPU memory measurements and Fourier and
FSC comparisons at 256- and 512-pixel input sizes.

## Pose application

The scattering model selects how each particle's pose is applied, and
`--rotate_mode` is needed only to override it. For the `projection`,
`firstborn`, `rytov` and `ctf` models the pose is applied as `surface`: the
exit wave is computed from the unrotated volume's transform, sampled on the
posed Ewald surface with a non-uniform FFT. For `multislice` it is `exact`: the volume is rotated through its transform at
the rotated frequencies. Neither interpolates, so the forward model carries
no interpolation error, and `surface` is also faster per particle than
rotating the volume. Both carry gradients to the rotations and shifts,
so `--lr_R` and `--lr_T` refine poses through whichever the model takes.
`--rotate_mode real` or `fourier` selects trilinear interpolation
explicitly. See
[Sampling the Ewald surface](../concepts/conventions.md#sampling-the-ewald-surface).

Under `exact` and `surface` the map is multiplied by a soft sphere before every pose is applied:
1 out to 0.925 of half the box, then a cosine to 0 at 0.98 of it. An exact
rotation is periodic, so density placed beyond the box's inscribed sphere
re-enters the posed volume at the opposite face. Without the window the fit
places noise in the box corners, where nothing in the data constrains it, and
the rotation then adds that noise to the predicted images. On EMPIAR-10551
(box 432, 5,000 particles per half, Rytov), the unwindowed fit held 4.1% of
its energy beyond the window's flat region, against 1.1% with the window.
Scored against the other half's images, it was worse by 20.8 nats per particle,
and worse for 99.3% of the particles; its unmasked half-map FSC was 1.988 Å,
against 1.871 Å. The written maps are the windowed ones, which the forward
model saw. The converged solve draws its curvature probes inside the same
window, so the prior's weight is measured where the data constrain the map.
A run warns when `--fsc_mask` places more than 1% of its weight beyond the
window's flat region, since the particle may then not fit the box.

`surface` never forms the posed volume, but it brings corner density into the
image in the same way. The image is sampled on the box's own frequency grid,
so density projected past one edge returns at the opposite edge, and nothing
is clipped along the beam. For corner density the two modes give the same
image, and a reconstruction through either, windowed or not, is the same to
four decimals, so the window applies to both. `real` and `fourier` are not
windowed: they clip what leaves the box instead of wrapping it.

## Symmetry

`--symmetry` enforces a point-group symmetry (e.g. `C3`, `D7`, `I1`) on the
volume every epoch. Omit it for C1 (no symmetry). The default
`--symmetry_mode exact` averages the group through the volume's own transform
at rotated frequencies, computed with a non-uniform FFT (Barnett et al. 2019;
Shih et al. 2021), so no interpolation attenuates the map. `real` and
`fourier` rotate the volume with trilinear interpolation instead, which loses
amplitude on every epoch; see
[Conventions](../concepts/conventions.md#applying-a-pose-real-space-or-fourier-space)
for the measured loss. `--symmetry_batchsize` lowers the memory of those two
modes on a large box. An I1 average of a 560³ map takes about 30 s and 5 GiB
on a GPU with `exact`.

## Starting volume

A reconstruction starts from zeros unless `--init_volume` names a map (.mrc,
in volts) on the reconstruction's grid or an integer multiple of it; a finer
map is block-averaged down, which is what `--test_run` binning requires.
`--init_lowpass` filters the starting map to a given resolution in Å first.
Both halves of a gold-standard run start from the same map, so it should
carry no detail finer than the resolution the halves are meant to establish
independently; a 15 Å low-pass is a common choice.

A start matters most for strongly scattering specimens. With a peak projected
phase of several radians the loss has wrapped-phase local minima, and a
reconstruction from zeros can settle in one: in simulation, a specimen with a
peak phase near 17 rad reached FSC = 0.5 at 6.4 Å from zeros and 1.3 Å from
its own map low-passed to 15 Å. Protein specimens, with peak phases near
1 rad, converge from zeros.

## Ewald-sphere curvature sign

`--ews_curvature_sign` selects the sign of the Ewald-sphere curvature. Which
sign describes a dataset is a property of the instrument's image geometry,
not of the software that produced the particle file, so a new dataset should
be reconstructed with both. The wrong sign costs resolution wherever the
curvature matters, which for a particle of diameter D at wavelength λ is
below about √(2λD). A simulated stack and its reconstruction must
use the same sign.

## Refining poses and defocus

`--lr_R`, `--lr_T` and `--lr_D` set learning rates for the per-particle
rotations, the per-particle shifts, and one defocus offset that every
particle shares. All three are unset by default, which holds the values of
the `.cs` file fixed. `--defocus_offset` adds a constant, in Å, to every
particle's `dfu` and `dfv`, and is the starting point of `--lr_D`. A
refinement normally starts from an existing map, given as `--init_volume`:

```bash
specter reconstruct particles --config reconstruct.toml \
    --init_volume map.mrc --lr_R 1e-4 --lr_T 1e-2
```

A run that sets any of the three keeps the Adam result and skips the
converged solve. [Limitations](#limitations) states what has been validated.

### Astigmatism, defocus and Cs per micrograph

To correct the astigmatism of each micrograph, use
[`specter refine ctf`](ctf-refinement.md), which holds the map fixed. The
settings below refine the same terms alongside the map and are experimental.

`--ctf_groups` names the unit that shares one transfer-function correction:
`micrograph` reads `location/micrograph_uid`, then `location/micrograph_path`,
then `motion/path` (which reference-based motion correction writes once per
micrograph); `exposure_group` reads `ctf/exp_group_id`. Within each group,

- `--lr_A` refines the astigmatism as two components in Å. The first
  lengthens each particle's half-astigmatism $(d_u - d_v)/2$ along its own
  axis, and the second adds astigmatism at 45° to that axis. In vector form,
  $h(\cos 2\theta, \sin 2\theta)$ becomes
  $(h + x)\,\hat e + y\,\hat e_\perp$. Two components are used rather than a
  magnitude and an angle, because the angle wraps and is undefined at zero
  astigmatism.
- `--lr_M` refines a mean-defocus offset in Å, added to $d_u$ and $d_v$.

`--lr_Cs` refines one spherical-aberration offset in mm, shared by every
particle.

A micrograph holds tens of particles, so its correction carries the noise of
those few images. `--prior_astigmatism` and `--prior_defocus` place a
zero-mean Gaussian prior, of the given standard deviation in Å, on each
group's correction. The refined value is then the posterior mode, which
shrinks a correction determined to $s$ by its data towards zero by the factor
$\tau^2/(\tau^2 + s^2)$. The prior enters the mean-squared-error loss after
division by $NP/(2\sigma^2)$, where $N$ is the number of particles, $P$ the
number of pixels and $\sigma^2$ the batch's mean squared residual, the
noise variance to the small fraction that the signal contributes.

A run that refines any of these terms writes `ctf_<half>.npz`, which holds
every particle's refined `dfu`, `dfv`, `dfang` and `cs` in the order of
the reconstructor's particles, together with the corrections themselves.
`Reconstructor.exit_waves` and `Reconstructor.images_from_waves` split the
forward model at the transfer function. With the map and poses held fixed,
the exit waves of a batch are computed once and only the transfer function
is differentiated, and the NUFFT's backward is itself differentiable, so
second derivatives (a Newton step) pass through the anisotropic-magnification
warp as well.

## Pairing rows to images

Row *i* of the `.cs` file is slice *i* of the stack. This pairing remains
valid when a dataset is copied between machines, which a CryoSPARC project's
own layout does not.

CryoSPARC does not write its stacks in row order. It records the location of
each row's image in two columns, `blob/path` and `blob/idx`, and a Restack
Particles job writes its output in the order it reads its inputs, which
leaves `blob/idx` a permutation of the rows. Reading such a stack by row
pairs every pose with another particle's image. No diagnostic reveals the
error: the loss falls and the per-image statistics are those of real
particles, while the map is wrong.

The pairing is therefore checked. When the `.cs` file carries `blob/idx`, or
a sibling `.cs` of the same particle group does, and it reports that the
stack is not in row order, the run is refused:

```
particles.cs says its images are not in row order: row 0 is slice 370 of
batch_0_restacked.mrc, not slice 0.
```

A passthrough file separated from its siblings carries nothing to check
against. Row order is then assumed and cannot be verified.

A refused dataset can be put into row order once, with
`specter.io.write_row_ordered_csfile`:

```python
from specter.io import write_row_ordered_csfile

write_row_ordered_csfile("J398/J398_passthrough_particles.cs", "j398.cs")
```

This call reorders the rows and leaves the images in place: the stack stays
where CryoSPARC wrote it, and `j398.cs` is sorted into its slice order, with
each pose carried onto its own particle's row and `blob/idx` equal to the
row number. On a 1000-particle set the result is a 628 KB file written in
under a second, against 774 MB to rewrite the stack. The file also merges
the poses and the image addresses, which a CryoSPARC particle group keeps
separate.

Reordering rows needs them to account for every slice of one stack, since row
*i* can only be slice *i* if slice *i* belongs to the set at all. Passing
`stack_out` writes a new stack in the metadata's row order instead, which
handles a subset or several source stacks and produces a pair that reads on a
machine the CryoSPARC project is not on:

```python
write_row_ordered_csfile(
    "J398/J398_passthrough_particles.cs", "j398.cs", stack_out="j398.mrcs"
)
```

Either form has to run where `blob/path` still resolves and every `.cs` of
the particle group is present. Alternatively, the CryoSPARC stack can be
read in place, unchanged:

```bash
specter reconstruct particles ... --address_by_blob_idx true
```

## Job tracking

Every reconstruction is tracked by `specter jobs`. [Manage jobs](jobs.md)
describes the directory layout, the contents of `job.json`, and the
`specter jobs list`, `show` and `diff` commands. `--project` and `--job_id`
behave as documented there.

## Limitations

The converged solve holds poses, shifts and defocus fixed. A run that sets
`--lr_R`, `--lr_T`, `--lr_D`, `--lr_A`, `--lr_M` or `--lr_Cs` therefore
keeps the Adam result and skips
the solve, with a warning. The solve also runs only for `--halfset gold`,
since its prior needs both halves; `--halfset A`, `B` and `all` stop after
the Adam stage.

The prior depends on the Adam half-maps' FSC, so it depends on the mask that
FSC is measured in. Scaling every $\lambda(k)$ by a factor between 0.3 and 3
(RELION's regularisation parameter $T$) left the half-map FSC, the
map-to-model FSC and the cross-half FSC of the result unchanged on
EMPIAR-13202.

Pose, translation, and defocus refinement (`--lr_R`/`--lr_T`/`--lr_D`) are
validated against ground truth only with the map held fixed (no `--lr`).
Under that condition each group, and all three together, recover simulated
particles' true rotations, shifts and defocus from errors of 3°, 2 Å and
300 Å, to within 0.05°, 0.02 Å and 2 Å on noiseless images; with Poisson
noise they settle where refinement started from the truth also settles,
the noise-limited optimum (0.14°, 0.07 Å and 3 Å for 16 particles of 6BDF
[Campbell et al. 2015] at 4 Å and 50 e⁻/Å²). `--lr_D` refines one defocus
offset that every particle shares. Refinement alongside the map, where a rotation or shift of
the map can trade against the poses, is not validated, and a run that sets
`--lr` together with any of these is experimental.

`--lr_A`, `--lr_M` and `--lr_Cs` are experimental. The following was measured
on EMPIAR-13202 at 100 kV (250,048 particles, 7,067 micrographs, Rytov):

- With the map held fixed, Newton steps on the per-micrograph astigmatism,
  taken with the gradient and Hessian of `Reconstructor.images_from_waves`,
  reproduced a grid search of the same objective to 1.2 Å (correlation 0.999),
  and the map rebuilt with them improved from 1.903 to 1.862 Å. The
  command-line options step with Adam instead, which has not been tested on
  this dataset with the map held fixed.
- Refined by Adam alongside the map at a constant learning rate, the
  astigmatism corrections scattered by 7 Å about the Newton values, and the map
  rebuilt with them was worse (1.879 Å).
- The per-micrograph mean-defocus correction did not improve the map.
- A Cs offset is shared by every particle, so the map absorbs much of it. With
  the map held fixed the refined offset was −0.0011 mm, where −0.0046 mm gives a
  better map. Refined alongside the map it was −0.0042 and −0.0030 mm in the
  two halves.

## References

- Barnett, A. H., Magland, J., & af Klinteberg, L. (2019). A parallel
  nonuniform fast Fourier transform library based on an "exponential of
  semicircle" kernel. *SIAM Journal on Scientific Computing*, 41(5),
  C479–C504.
  [doi:10.1137/18M120885X](https://doi.org/10.1137/18M120885X)
- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Fromm, S. A., O'Connor, K. M., Purdy, M., Bhatt, P. R., Loughran, G.,
  Atkins, J. F., Jomaa, A., & Mattei, S. (2023). The translating bacterial
  ribosome at 1.55 Å resolution generated by cryo-EM imaging services.
  *Nature Communications*, 14(1), 1095.
  [doi:10.1038/s41467-023-36742-3](https://doi.org/10.1038/s41467-023-36742-3)
- Harauz, G., & van Heel, M. (1986). Exact filters for general geometry three
  dimensional reconstruction. *Optik*, 73, 146–156.
- Henderson, R., Sali, A., Baker, M. L., Carragher, B., Devkota, B., Downing,
  K. H., et al. (2012). Outcome of the first electron microscopy validation
  task force meeting. *Structure*, 20(2), 205–214.
  [doi:10.1016/j.str.2011.12.014](https://doi.org/10.1016/j.str.2011.12.014)
- Punjani, A., Rubinstein, J. L., Fleet, D. J., & Brubaker, M. A. (2017).
  cryoSPARC: Algorithms for rapid unsupervised cryo-EM structure
  determination. *Nature Methods*, 14(3), 290–296.
  [doi:10.1038/nmeth.4169](https://doi.org/10.1038/nmeth.4169)
- Rosenthal, P. B., & Henderson, R. (2003). Optimal determination of particle
  orientation, absolute hand, and contrast loss in single-particle electron
  cryomicroscopy. *Journal of Molecular Biology*, 333(4), 721–745.
  [doi:10.1016/j.jmb.2003.07.013](https://doi.org/10.1016/j.jmb.2003.07.013)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach
  to cryo-EM structure determination. *Journal of Structural Biology*,
  180(3), 519–530.
  [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Scheres, S. H. W., & Chen, S. (2012). Prevention of overfitting in cryo-EM
  structure determination. *Nature Methods*, 9(9), 853–854.
  [doi:10.1038/nmeth.2115](https://doi.org/10.1038/nmeth.2115)
- Shih, Y.-h., Wright, G., Andén, J., Blaschke, J., & Barnett, A. H. (2021).
  cuFINUFFT: A load-balanced GPU library for general-purpose nonuniform FFTs.
  In *2021 IEEE International Parallel and Distributed Processing Symposium
  Workshops (IPDPSW)* (pp. 688–697). IEEE.
  [doi:10.1109/IPDPSW52791.2021.00105](https://doi.org/10.1109/IPDPSW52791.2021.00105)
