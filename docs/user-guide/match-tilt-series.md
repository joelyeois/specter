# Match a recorded tilt series

`specter match tiltseries` derives a tomogram and a tilt-series simulation
from a recorded tilt series. It matches how the series was recorded, how thick
the specimen is and, when asked, how crowded it is. It does not identify what
the specimen contains. It measures the dose each image detected, the
acquisition order and the thickness of the specimen, and writes the two
configs that `specter build tomogram` and `specter simulate tiltseries` run.
It uses no particle positions, and runs simulations only to measure the
crowding.

## Running it

```bash
specter match tiltseries \
    --stack_path TS_029.st \
    --mdoc_path TS_029.mrc.mdoc \
    --tilt_path TS_029.rawtlt \
    --tomogram_path TS_029.rec \
    --detector_model k2_300kv \
    --defocus 29000 \
    --targets 4UG0,4V59
```

The run writes four files to `match_tiltseries/`:

- `matched_tomogram.toml`, the specimen;
- `matched_tiltseries.toml`, the acquisition;
- `match_report.md`, every value with its source, and what was not measured;
- `match_report.png`, the detected dose against tilt.

From that directory, one command builds the specimen and images it:

```bash
specter simulate tiltseries --config matched_tiltseries.toml \
    --tomogram_config matched_tomogram.toml
```

## Crowding

By default the space around the targets is filled as densely as the packer
allows, which suits the cytosol of a cell. A purified, reconstituted or lysate
sample is far more dilute. `--measure_crowding` measures the crowding from the
tomogram and sets the filler to it:

```bash
specter match tiltseries \
    --stack_path TS_5_4.st \
    --mdoc_path TS_5_4.mdoc \
    --tomogram_path TS_5_4.mrc \
    --detector_model falcon4i_300kv \
    --defocus 22000 \
    --targets 6QZP:60,1AEW:60 \
    --measure_crowding
```

The measurement simulates the matched specimen at five filler fractions, which
takes a few minutes each on a GPU. A dataset takes one more trial for every
other series. In a dataset of more than ten series, ten that span the measured
thicknesses are used. The trials are reconstructed by the command itself and
deleted. Their contrasts are kept in `crowding_trials.csv`.

The tomogram must be a weighted back-projection. A denoised, deconvolved or
iterative reconstruction does not hold the same noise inside and outside the
specimen, and its contrast cannot be compared with the trials.

## A whole dataset

Writing `{name}` for the part of the paths that differs between series makes
the command measure every series of a dataset:

```bash
specter match tiltseries \
    --stack_path 'stacks/{name}.st' \
    --mdoc_path 'mdocs/{name}.mrc.mdoc' \
    --tilt_path 'stacks/{name}.rawtlt' \
    --tomogram_path 'tomograms/{name}.rec' \
    --defocus_path 'ctf/{name}.defocus' \
    --detector_model k2_300kv \
    --targets 4UG0:250,4V59:80 \
    --n_tomograms 60
```

The quotes keep the shell from expanding the braces. A series that lacks one
of the files, or that cannot be measured, is left out and named in the report.

The run writes:

- `configs/0001/`, `configs/0002/` and so on, one pair of configs per tomogram;
- `simulate.sh`, one command per tomogram, to be run whole or divided between
  devices;
- `dataset_report.md`, what each series measured and the ranges they span;
- `series/<name>/`, the report and configs of each series on its own.

The simulated tomograms span the recorded ones and copy none of them. Each
takes its tilt angles and its dose from one series, with the series used in
turn. Its thickness and its defocus are drawn uniformly between the smallest
and the largest value measured, and so is its filler when the crowding is
measured. The number of copies of each target holds at
the median thickness and scales with the thickness drawn. The same `--seed`
gives the same configs.

## Inputs

| Input | Flag | Provides |
| --- | --- | --- |
| tilt series | `--stack_path` | the detected dose, from the counts and the noise |
| SerialEM metadata | `--mdoc_path` | acquisition order, tilt angles, pixel size, voltage, counts per electron |
| the stack's own angles | `--tilt_path` | which recorded tilts the stack holds, and in what order |
| reconstruction | `--tomogram_path` | the specimen's thickness and crowding |
| detector | `--detector_model` | MTF and DQE(0) |
| defocus | `--defocus` or `--defocus_path` | a CTF fit of the series: a value, or an IMOD `.defocus`, AreTomo3 `_CTF.txt` or CTFFIND `.txt` file |
| absorption by protein | `--inelastic_mfp_specimen` | its inelastic mean free path, when the default does not suit |
| particles to pick | `--targets` | the structures written to the pick files, each with its number of copies after a colon if wanted |

The stack must hold sums of counted frames at the recorded pixel. A stack
that was binned, filtered, dose-weighted or aligned has lost the noise the
dose is read from. The command tests for this and reports it.

## What is measured

**Dose.** The counts of each image divided by the counts per electron give
the electrons detected. The noise gives them a second time without any
calibration: counted electrons follow a Poisson distribution, so the noise
power of an image relative to its mean is the reciprocal of the electrons per
pixel. When the two disagree by more than 25%, the noise is used and the
report says so. The dose written to the config is the incident dose that
leaves these counts in the simulated detector, after the losses in a specimen
of the measured thickness. The dose recorded in the `.mdoc` is compared with
it and not used.

**Thickness.** The specimen has structure at 400 to 80 Å and the space around
it has noise alone, so the variance of that band against depth marks the two
faces. A box, with one level inside and one outside, is fitted to that
variance in 16 tiles of the field, and the thickness is the median width of
the boxes along the specimen's normal. A lamella inclined to the
reconstruction is therefore not overestimated. When fewer than half the tiles
show a clear box, or the tiles disagree, the thickness is taken from the
losses with tilt instead and the report says so. The report also warns when
the losses give more than 2.5 times the thickness of the tomogram.

**Crowding.** The noise of a tomogram is the same inside the specimen and in
the empty space around it. The variance inside over the variance outside, less
one, is therefore the signal of the specimen in units of the noise. It is
measured between 200 and 120 Å, where the reconstruction filter multiplies both
variances and cancels, and is the median over 16 tiles, so that a vesicle or a
carbon edge in a few of them does not set it. The contrast also depends on the
defocus, the dose, the tilts and the thickness, which scale it alike at every
filler. One series is therefore simulated at five filler fractions, which gives
the growth of the contrast with the filler, and every other series at one of
them, which gives its scale. The filler written is the one at which the scaled
curve reaches the contrast measured, interpolated between the trials.

The contrast rises up to a filler of 0.2 to 0.3 and then falls, because
molecules packed against one another fill the volume more evenly. A specimen
packed until nothing more fits shows the contrast of a filler of about 0.17.
The last trial is therefore a packed specimen. When the contrast measured
reaches 85% of that trial's, the specimen is written as packed, at a filler of
0.4, and the report states that its crowding was not resolved.

**Tilts.** The angles are written in acquisition order, which sets how
radiation damage accumulates.

**Absorption.** Protein absorbs more electrons than the ice it displaces, which
gives particles much of their contrast at 400 to 200 Å. The strength is set by
the inelastic mean free path of protein, which is not measured here. The
default, 2460 Å at 300 kV, is derived from the composition of protein, and
other estimates run from 1915 to 3170 Å. `--inelastic_mfp_specimen` sets it: a
shorter path gives particles more contrast at coarse detail. When simulated
particles are weaker than the recorded ones at that detail while the dose and
the defocus agree, a shorter path is the setting to try.
It raises the contrast the crowding is measured from as well, so a filler
measured at one value does not hold at another.

**Filler.** The background is the CryoETSim table of cytosolic species, packed
until it jams unless the crowding is measured. When a
target is a ribosome, the table's 15 ribosomes and ribosomal subunits are left
out, because they would be unlabelled copies of the target.

## Accuracy

The dose and the thickness were tested on the 20 tilt series of EMPIAR-10988,
cryo-FIB lamellae of *Schizosaccharomyces pombe* recorded on a K2 detector (de
Teresa-Trueba et al. 2023), and the filler on simulations:

| Quantity | Compared with | Agreement |
| --- | --- | --- |
| detected dose, from noise | detected dose, from counts | 0.93 to 0.97 of it in every series |
| thickness, from the tomogram | extent of the deposited cytosol annotation along the normal | correlation 0.98; median ratio 0.93, range 0.84 to 1.17 |
| thickness, from the tomogram | thickness set in 15 simulations, 70 to 206 nm | median ratio 0.99, range 0.95 to 1.03 |
| filler, from the tomogram | filler of 8 dilute simulations, 0.007 to 0.044, reconstructed with AreTomo3 | median ratio 1.26, range 0.9 to 1.4 |
| filler, from the tomogram | simulations of two lamellae, 151 and 264 nm, at fillers of 0.03 and 0.1 | 0.027 to 0.037, and 0.080 to 0.147 |
| filler, from the tomogram | the same lamellae at six fillers from 0.2 to packed | reported as packed in every case |

The two largest ratios belong to the two thinnest lamellae, of 55 and 66 nm.
Seven more simulations, 210 to 285 nm thick, had too little empty space around
the specimen to be measured. In all 20 series the `.mdoc` recorded more than
the dose the images show, by a factor of 1.3 to 1.9.

One of the series, TS_029, was simulated from its matched configs. At zero
tilt the simulated image holds 0.78 detected electrons per Å² and the recorded
image 0.77. At 50° they hold 0.59 and 0.48.

## Limitations

- **Ice and coating.** The counts of the recorded series fall faster with tilt
  than the thickness of the cell material explains, because ice and coating on
  the lamella absorb as well. The matched dose accounts for them near zero
  tilt only, so the simulated images at high tilt are too bright. The report
  gives the thickness of everything that absorbs beside the measured one.
- **Crowding.** The measured filler assumes the numbers of the targets given,
  which contribute to the contrast, and the species of the filler table. It is
  an amount of generic protein, not a concentration of the real one. Membranes
  that cross most of the field raise it. Programs weight the tilts of a
  reconstruction differently, which changes the contrast: AreTomo3 gives high
  tilts less weight than IMOD does, and the filler read from its tomograms is
  about 25% too high. Fillers above about 0.15 are not told apart from a packed
  specimen. The 85% that separates them was set on the simulations in the table.
- **Contents.** Neither the molecules around the targets nor the number of
  targets is measured. Membranes, organelles, filaments, microtubules, gold
  beads and carbon film are not detected and not added. The tomogram config
  takes a table for each.
- **Deformation.** Bending of the specimen under the beam and errors of the tilt
  alignment are not measured and not simulated.
- **Defocus.** The defocus is not measured. Without `--defocus` or
  `--defocus_path` the acquisition target is used, with a warning.
- **Phase plate.** The phase shift is a setting, and its change over a series
  is not modelled.
- **Reconstruction.** The simulated series must be reconstructed with the
  software, filter and voxel size of the real one before the two are compared.
- **Particle picking.** Matched settings do not guarantee that a picker which
  performs well on the simulation performs as well on the data.

## See also

- [Build a tomogram specimen](build-tomogram.md)
- [Generate a tilt series](tilt-series.md)
- [Match an experimental dataset](dataset-twin.md), for particle stacks

## References

- de Teresa-Trueba, I., Goetz, S. K., Mattausch, A., Stojanovska, F.,
  Zimmerli, C. E., Toro-Nahuelpan, M., et al. (2023). Convolutional networks
  for supervised mining of molecular patterns within cellular context.
  *Nature Methods*, 20(2), 284–294.
  [doi:10.1038/s41592-022-01746-2](https://doi.org/10.1038/s41592-022-01746-2)
