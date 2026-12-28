# Refine the poses per particle

`specter refine poses` refines the rotation and in-plane shift of every
particle against a reconstruction. It reads the particles and the two half
maps of a [`specter reconstruct particles`](reconstruction.md) run, and writes
the same `.cs` file with corrected poses. A second reconstruction from that
file gives the improved map.

The refinement is local. It corrects poses that are already within a degree
or two of the truth, such as those of a converged refinement in other
software, and does not search for the pose of a particle that has none.

## Basic usage

```bash
specter reconstruct particles --config reconstruct.toml
specter refine poses \
    --cs_path particles.cs --images_path particles.mrcs --dose 40 \
    --map_A reconstructions/J001/volume_A.mrc \
    --map_B reconstructions/J001/volume_B.mrc \
    --max_resolution 2.0
specter reconstruct particles --config reconstruct.toml \
    --cs_path pose_refinements/J002/particles.cs
```

`--max_resolution` is the finest resolution compared, and should be about the
resolution of the half maps. `--dose`, `--scattering_model` and
`--ews_curvature_sign` take the values of the reconstruction. There is no
learning rate or number of iterations to choose.

`--start_resolution` is for poses that may be more than half a degree off.
The first iterations then fit a band that widens from that resolution to
`--max_resolution`, which keeps a particle from settling in a neighbouring
minimum of the fine band. A value near 8 Å suits errors of a few degrees.

`--device 0,1` places each half on its own GPU, and any number may be listed: with
`--device 0,1,2,3`, half A is spread over GPUs 0 and 2 and half B over 1 and 3. On
one device the two halves share it.

## Outputs

Each run writes a numbered directory under `pose_refinements/`:

| File | Contents |
|---|---|
| `particles.cs` | The input file with only `alignments3D/pose` and `alignments3D/shift` changed |
| `corrections.png` | The distribution of the corrections, beside the size that noise alone would give |
| `corrections.npz` | Each particle's rotation correction (degrees), shift correction (Å) and their standard deviations |
| `job.json` | Settings, the RMS corrections and the RMS that noise alone would give |

The run reports the RMS rotation and shift it applied beside the RMS that the
noise of the particles alone would produce. Corrections several times larger
than that noise are errors of the input poses. Corrections of about the same
size mean that the input poses were already as precise as the particles
allow, and the command warns that a second reconstruction is unlikely to
improve.

Other software can use the poses by matching `uid`.

## Method

The correction of a particle has five components: a rotation vector
$\boldsymbol\omega$ in radians and a shift $\boldsymbol\delta$ in Å. The rotation
is applied on the left of the particle's rotation, $R \to \exp([\boldsymbol\omega]_\times)\,R$,
and is folded into $R$ after every step, so the unknown is always a small
vector about the current pose. This parameterisation has no singular
orientation and no constraint to maintain.

The corrections minimise the negative log-likelihood of each particle under
Gaussian noise of the measured power spectrum, from 20 Å to
`--max_resolution`, with the map and the transfer function held fixed.
Particles share no parameter, so the normal equations are one $5 \times 5$
system per particle. With $J$ the derivative of the predicted image in the
five components, $W$ the noise weights and $r$ the residual, each iteration
solves

\[
\left(J^\mathsf{T} W J + \lambda\,\operatorname{diag}(J^\mathsf{T} W J)\right)\,\Delta = J^\mathsf{T} W r
\]

for every particle. A step is kept where it lowered that particle's
objective. Where it did not, the particle returns to its previous pose and
its damping $\lambda$ is raised. A step is limited to 1° and 2 Å.

The derivatives $J$ are computed in one of two ways, chosen by `--jacobian`:

- **`finite_difference`** (default). The derivative in each rotation component
  is a finite difference of the forward model, and the four poses of a
  particle are computed in one scattering call. The derivative in the shift is
  a phase ramp on the predicted image, since the image is displaced by the
  shift.
- **`forward_mode`**. The derivatives in all five components come from
  forward-mode automatic differentiation of the forward model. They agree with
  backpropagation to the precision of the transforms.

The two give the same poses. On 1,000 particles of EMPIAR-10551 iterated to
convergence they differed by 0.001° and 0.003 Å RMS, against 0.04° and 0.04 Å for
noise alone. Forward mode takes about 2.5 times as long under the Rytov model
and 5 to 9 times as long under multislice, so it serves to verify the default
or to refine by automatic differentiation where that is the aim.

Neither method back-propagates, so the refinement runs under every scattering
model and its memory does not grow with the model's depth. The transfer
function of a particle does not depend on its pose and is computed once.

The inverse of $J^\mathsf{T} W J$ in the last iteration is the covariance that the
noise of the particle allows. On simulated particles refined from their true
poses, the RMS displacement equals the value it predicts.

Each half is refined against its own half map and the halves exchange
nothing, so the half-map FSC of the second reconstruction remains a fair
measure.

## Measured gains

Three icosahedral capsids and one ribosome were refined once with the Rytov
model, starting from CryoSPARC's poses. The gain follows how wrong those poses
were. On the capsids the rotation corrections were 3.3 to 3.8 times the size
that noise alone would give, and on the ribosome 1.2 times:

| Dataset | Particles | Rotations moved, noise alone | Shifts moved, noise alone |
|---|---|---|---|
| EMPIAR-10551 | 39,647 | 0.15°, 0.04° | 0.07 Å, 0.04 Å |
| EMPIAR-12391 | 23,342 | 0.15°, 0.04° | 0.09 Å, 0.06 Å |
| EMPIAR-10083 | 47,911 | 0.15°, 0.05° | 0.26 Å, 0.12 Å |
| EMPIAR-11377, 70S ribosome | 120,000 | 0.040°, 0.033° | 0.053 Å, 0.040 Å |

The bands of the map-to-model FSC are those around the resolution $r$ of the
first map ($1.26\,r$ to $1.105\,r$, $1.105\,r$ to $r$, and $r$ to $0.92\,r$):

| Dataset | Mask-corrected resolution (Å), before and after | Map-to-model FSC, before | After |
|---|---|---|---|
| EMPIAR-10551, $r = 1.60$ Å | 1.603, 1.583 | 0.727, 0.487, 0.298 | 0.742, 0.529, 0.343 |
| EMPIAR-12391, $r = 2.16$ Å | 2.169, 2.149 | 0.443, 0.279, 0.113 | 0.451, 0.302, 0.134 |
| EMPIAR-10083, $r = 3.20$ Å | 3.203 and 3.225, 3.102 | 0.562, 0.340, 0.151 | 0.597, 0.399, 0.212 |
| EMPIAR-11377, $r = 1.65$ Å | 1.652, 1.647 | 0.474, 0.311, 0.137 | 0.478, 0.316, 0.142 |

The map before refinement was reconstructed twice from different seeds. The
two resolutions agreed to 0.001 Å except on EMPIAR-10083, for which both are
given. A second round on EMPIAR-10551 moved the poses by 0.01° and did not
change the map.

The ribosome shows the case in which refinement has little to add. The command
warned that a new reconstruction was unlikely to improve, and the map gained
0.005 Å. Its particles are a random 120,000 of the 669,305 complete ribosomes in
the dataset, all of which CryoSPARC had used to refine the starting poses.

## Limitations

Poses that are already near the noise limit leave little to gain. The three
datasets with a clear gain are icosahedral capsids, and the one structure
without symmetry started from poses near that limit, so the gain on asymmetric
particles with less accurate poses has not been measured.

The finite-difference derivatives are approximate, within about 2% for the
rotations. The phase ramp is exact only without an anisotropic-magnification
matrix: a magnified image is not periodic at the edge of its box, and the
derivative was about 7% off on EMPIAR-10551. Such an error changes the steps
taken more than the pose they converge to.

The refinement takes 17 ms per particle and 5.8 GiB on one GPU per half at a
box of 432.

A particle whose pose is far outside the capture range is not recovered and
is left near where it started. `--start_resolution` widens that range to a
few degrees and no further.

Multislice is supported, but it is much slower and has not been found to give
different poses. On 300 particles of the P22 capsid (EMPIAR-10083, 650 Å across,
300 kV, a box of 560, fitted to 3.5 Å), refined against one map under both
models, the poses differed by 0.002° and 0.003 Å RMS, against 0.05° and 0.13 Å
for noise alone. Multislice took 3.2 s per particle and the Rytov model 44 ms.

The particle file, `.cs` or `.star`, must assign its particles to two half-sets and
must name each one's image (`blob/idx` or `rlnImageName`).
