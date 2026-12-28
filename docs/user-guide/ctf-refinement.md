# Refine the CTF

`specter refine ctf` refines the astigmatism of every micrograph, the
beam tilt, trefoil and tetrafoil of every exposure group, or both, against a
reconstruction. It reads the particles and the two half maps of a
[`specter reconstruct particles`](reconstruction.md) run, and writes the same
particle file, CryoSPARC `.cs` or RELION `.star`, with the corrected values. A second
reconstruction from that file gives the improved map.

An astigmatism estimated from a micrograph's own power spectrum is limited by
that micrograph's signal. The reconstruction holds the signal of the whole
dataset, so comparing each micrograph's particles with it determines the
astigmatism more precisely.

## Basic usage

```bash
specter reconstruct particles --config reconstruct.toml
specter refine ctf \
    --cs_path particles.cs --images_path particles.mrcs --dose 40 \
    --map_A reconstructions/J001/volume_A.mrc \
    --map_B reconstructions/J001/volume_B.mrc \
    --max_resolution 2.0
specter reconstruct particles --config reconstruct.toml \
    --cs_path ctf_refinements/J001/particles.cs
```

`--max_resolution` is the finest resolution compared, and should be about the
resolution of the half maps. `--dose`, `--scattering_model` and
`--ews_curvature_sign` take the values of the reconstruction. There is no
learning rate or number of iterations to choose.

`--star_path particles.star` replaces `--cs_path` for a RELION file, and the output is
then `particles.star`.

`--device 0,1` places each half on its own GPU, and any number may be listed: with
`--device 0,1,2,3`, half A is spread over GPUs 0 and 2 and half B over 1 and 3. On
one device the two halves share it. A group is refined on one GPU, so a half with
fewer groups than GPUs leaves some unused, with a warning.

## Choosing the terms

Each term has its own flag, and whichever are on are refined together. The terms
left out keep their recorded values.

| Flag | Default | One value per | Columns written |
|---|---|---|---|
| `--astigmatism` | on | Micrograph | `ctf/df1_A`, `ctf/df2_A`, `ctf/df_angle_rad` |
| `--beam_tilt` | off | Exposure group | `ctf/tilt_A`, `ctf/shift_A` |
| `--trefoil` | off | Exposure group | `ctf/trefoil_A` |
| `--tetrafoil` | off | Exposure group | `ctf/tetra_A` |

```bash
specter refine ctf --config refine_ctf.toml --beam_tilt --trefoil --tetrafoil
specter refine ctf --config refine_ctf.toml --astigmatism false --beam_tilt
```

Astigmatism varies from micrograph to micrograph. Beam tilt, trefoil and tetrafoil
follow from the alignment of the microscope and the beam shift, so they are shared
by all particles recorded at one shift and need more particles to determine. An
image shift partly has the effect of a beam tilt, so `--beam_tilt` refines both.

The names are CryoSPARC's. The first two of its four tetrafoil values are secondary
astigmatism, which has the angular dependence of astigmatism. Refining one alone
leaves part of its error in the other, which is why the terms are solved for
together.

The recorded values are the starting point. Where the file records none of the
exposure-group terms being refined, or with `--from_zero`, one correction shared by
the whole dataset is found first, by opening the band from 8 Å to
`--max_resolution`. The half maps are then too coarse to refine astigmatism as well.
The order is the exposure-group terms with `--astigmatism false`, a reconstruction,
a second round of both, and only then all terms together.

After a large change of beam tilt, [`specter refine poses`](pose-refinement.md)
is recommended before the final reconstruction, because an image shift common to
an exposure group is indistinguishable from an offset of its particles.

### Groups

| Group | Columns read |
|---|---|
| Micrograph | `.cs`: `location/micrograph_uid`, else `location/micrograph_path`, else `motion/path`. `.star`: `rlnMicrographName` |
| Exposure group | `.cs`: `ctf/exp_group_id`. `.star`: `specterExposureGroup`, else `rlnOpticsGroup` |

The two half-sets are refined apart, so an optics group may end with a set of values
for each and be written as two groups. `specterExposureGroup` in the `.star` file
records which particles were together, and RELION ignores the column.

Without a micrograph column the command stops; `--ctf_groups exposure_group`
shares one astigmatism correction per exposure group instead. Without exposure
groups, or with a single one, one set of aberrations is fitted to the whole
dataset, with a warning.

## Outputs

Each run writes a numbered directory under `ctf_refinements/`:

| File | Contents |
|---|---|
| `particles.cs` or `particles.star` | The input file with only the refined terms changed |
| `agreement.png` | The astigmatism corrections of half B against those of half A |
| `agreement_aberrations.png` | The same for each exposure-group term, in radians at `--max_resolution` |
| `corrections.npz` | Each group's astigmatism correction, in Å; with exposure-group terms, the full value of every term instead, in radians at `--max_resolution` |
| `job.json` | Settings, the spread of the real errors, and the agreement of the halves |

The agreement figures show whether the corrections are real. Each half is refined
from its own particles against its own map, so noise does not repeat between
the halves, and points along the diagonal are errors of the micrograph
itself. A shapeless cloud means that the refinement found nothing to correct.
The two halves share a micrograph's error but not its noise, so the half-map
FSC of the second reconstruction remains a fair measure.

With exposure-group terms, each half's corrections are also applied to the other half's
particles, which had no part in them. `unseen_gain_per_particle` in `job.json` is
the resulting change in log-likelihood; it is positive only when the corrections
describe the microscope rather than the noise.

Other software can use the values by matching `uid`.

## Method

The correction of a group is a pair $(x, y)$ in Å. With $h = (d_u - d_v)/2$ the
half-astigmatism of a particle and $\hat e$ its direction, the astigmatism
vector $h\,\hat e$ becomes $(h + x)\,\hat e + y\,\hat e_\perp$. The mean defocus is
unchanged.

The corrections minimise the negative log-likelihood of the particles under
Gaussian noise of the measured power spectrum, from 20 Å to
`--max_resolution`, with the map and poses held fixed. Groups share no
parameter, so each has a least-squares problem of its own in two unknowns.
Forward-mode automatic differentiation of the forward model gives the
response of every pixel to both unknowns, for all groups at once, and the
Gauss-Newton method solves the problem in a few
steps. The derivatives are those of whichever forward model is selected, so
`--scattering_model` changes them with it. The exit waves do not depend on the
astigmatism and are computed once for all the steps of a group.

A micrograph holds tens of particles, so its correction carries their noise.
A zero-mean Gaussian prior shrinks a correction determined to $s$ by its data
by the factor $\tau^2/(\tau^2 + s^2)$. The width $\tau$ is measured: after two steps
without a prior, the covariance between the two halves' corrections is the
variance of the real errors alone.

### Exposure-group terms

Beam tilt with image shift has four unknowns in each exposure group, trefoil two and
tetrafoil four, each expressed as the phase it gives at
`--max_resolution`. With astigmatism, the two unknowns of every micrograph are
eliminated from its group's equations in closed form, so that one step solves
for all of them. Forward-mode differentiation gives the Gauss-Newton matrix
from every fourth particle of each micrograph, scaled to all of them, and the matrix
is kept between steps. It sets only how far a step goes. Backpropagation gives the
exact gradient from every particle at each step, and that alone determines where the
steps end.

Each half is refined against its own map, which keeps the halves independent. That
map contains the noise of the particles being fitted, imaged through the recorded
values, and draws the fit back towards them. The effect grows as the number of
particles falls: on EMPIAR-13202, with 125,000 particles in each half, it shortens
the astigmatism corrections by 7%, without a measurable effect on the map.

The prior is a Gaussian on the values themselves, with the mean and
covariance that the two halves share. It is measured when at least ten exposure
groups hold 30 particles in each half.

## Limitations

The gain depends on how wrong the input is. Three datasets were measured with
the Rytov model, starting from CryoSPARC's values. The last column is the
half-map FSC in the band just below the resolution of the first map
($1.105\,r$ to $r$):

| Dataset | Real error per micrograph (Å) | Half-map FSC, before and after |
|---|---|---|
| EMPIAR-13202, 100 kV, $r = 1.90$ Å | 29 / 24 | 0.401, 0.522 |
| EMPIAR-10551, 300 kV, $r = 1.60$ Å | 26 / 10 | 0.283, 0.305 |
| EMPIAR-12391, 200 kV, $r = 2.16$ Å | 5 / 5 | 0.303, 0.311 |

The refinement takes one correction per micrograph from the difference
between its images and the map. Any error common to all micrographs is partly
built into the map and is underestimated.

Setting every recorded aberration and image shift of EMPIAR-13202 to zero lowers
the resolution to 3.24 Å. Two rounds of the three terms with `--astigmatism false`, each followed by a
reconstruction, restored 1.89 Å and a map-to-model FSC of 0.253 between 2.1 and
1.9 Å. Poses and astigmatism were those refined with the original aberrations.

Where the recorded aberrations are already accurate, refining them adds nothing.
On EMPIAR-13202, starting from CryoSPARC's values, all terms and astigmatism alone gave the
same map-to-model FSC between 2.1 and 1.9 Å (0.255 and 0.256, against 0.228 before
refinement).

Mean defocus and spherical aberration are left as they are in the `.cs` file. On
EMPIAR-13202 a per-micrograph mean defocus did not improve the map. An error in
the spherical aberration cannot be told from an error in the pixel size: at
100 kV and 1.9 Å, a pixel size wrong by 0.08% has the effect of a
spherical-aberration error of 0.3 rad.

The particle file must assign its particles to two half-sets and must name each
one's image (`blob/idx` or `rlnImageName`), and most groups must have particles in both halves.
