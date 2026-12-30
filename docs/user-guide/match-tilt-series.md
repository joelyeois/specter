# Match a recorded tilt series

`specter match tiltseries` derives a tomogram and a tilt-series simulation
from a recorded tilt series. It matches how the series was recorded and how
thick the specimen is, not what the specimen contains. It measures the dose each image detected, the
acquisition order and the thickness of the specimen, and writes the two
configs that `specter build tomogram` and `specter simulate tiltseries` run.
It uses no particle positions and runs no simulation.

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

## Inputs

| Input | Flag | Provides |
| --- | --- | --- |
| tilt series | `--stack_path` | the detected dose, from the counts and the noise |
| SerialEM metadata | `--mdoc_path` | acquisition order, tilt angles, pixel size, voltage, counts per electron |
| the stack's own angles | `--tilt_path` | which recorded tilts the stack holds, and in what order |
| reconstruction | `--tomogram_path` | the specimen's thickness |
| detector | `--detector_model` | MTF and DQE(0) |
| defocus | `--defocus` | a CTF fit of the series |
| particles to pick | `--targets` | the structures written to the pick files |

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
faces. They are found in 16 tiles of the field, and the thickness is the
median distance between them along the specimen's normal. A lamella inclined
to the reconstruction is therefore not overestimated.

**Tilts.** The angles are written in acquisition order, which sets how
radiation damage accumulates.

**Filler.** The background is the CryoETSim table of cytosolic species. When a
target is a ribosome, the table's 15 ribosomes and ribosomal subunits are left
out, because they would be unlabelled copies of the target.

## Accuracy

The measurements were tested on the 20 tilt series of EMPIAR-10988, cryo-FIB
lamellae of *Schizosaccharomyces pombe* recorded on a K2 detector (de
Teresa-Trueba et al. 2023):

| Quantity | Compared with | Agreement |
| --- | --- | --- |
| detected dose, from noise | detected dose, from counts | 0.93 to 0.97 of it in every series |
| thickness, from the tomogram | extent of the deposited cytosol annotation along the normal | correlation 0.98; median ratio 0.96, range 0.90 to 1.29 |

The two largest ratios belong to the two thinnest lamellae, of 55 and 66 nm.
In all 20 series the `.mdoc` recorded more than the dose the images show, by a
factor of 1.3 to 1.9.

One of the series, TS_029, was simulated from its matched configs. At zero
tilt the simulated image holds 0.78 detected electrons per Å² and the recorded
image 0.77. At 50° they hold 0.59 and 0.48.

## Limitations

- **Ice and coating.** The counts of the recorded series fall faster with tilt
  than the thickness of the cell material explains, because ice and coating on
  the lamella absorb as well. The matched dose accounts for them near zero
  tilt only, so the simulated images at high tilt are too bright. The report
  gives the thickness of everything that absorbs beside the measured one.
- **Contents.** Neither the molecules around the targets nor the number of
  targets is measured. Membranes, organelles, filaments, microtubules, gold
  beads and carbon film are not detected and not added. The tomogram config
  takes a table for each.
- **Deformation.** Bending of the specimen under the beam and errors of the tilt
  alignment are not measured and not simulated.
- **Defocus.** The defocus is not measured. Without `--defocus` the
  acquisition target is used, with a warning.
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
