# Refine the CTF per micrograph

`specter refine ctf` refines the astigmatism of every micrograph against a
reconstruction. It reads the particles and the two half maps of a
[`specter reconstruct particles`](reconstruction.md) run, and writes the same
`.cs` file with corrected defocus values and astigmatism angles. A second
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

`--device 0,1` places each half on its own GPU. On one device the two halves
share it.

## Outputs

Each run writes a numbered directory under `ctf_refinements/`:

| File | Contents |
|---|---|
| `particles.cs` | The input file with only `ctf/df1_A`, `ctf/df2_A` and `ctf/df_angle_rad` changed |
| `agreement.png` | The corrections of half B against those of half A |
| `corrections.npz` | The two components of each group's correction, in Å |
| `job.json` | Settings, the spread of the real errors, and the agreement of the halves |

`agreement.png` shows whether the corrections are real. Each half is refined
from its own particles against its own map, so noise does not repeat between
the halves, and points along the diagonal are errors of the micrograph
itself. A shapeless cloud means that the refinement found nothing to correct.
The two halves share a micrograph's error but not its noise, so the half-map
FSC of the second reconstruction remains a fair measure.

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

Only astigmatism is refined. On EMPIAR-13202 a per-micrograph mean defocus did
not improve the map, and a spherical-aberration offset shared by every
particle could not be determined reliably with the map held fixed. Mean
defocus and spherical aberration are left as they are in the `.cs` file.

The `.cs` file must assign its particles to two half-sets and must hold the
image columns (`blob/idx`), and most groups must have particles in both halves.
