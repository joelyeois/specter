# Generate a particle stack

`specter simulate particles` simulates a cryo-EM particle stack from one
PDB/mmCIF structure. It renders the scattering potential, samples a pose, a
CTF and a dose per particle, propagates each particle through the forward
model (multislice by default), and writes a `.mrcs` stack with a
[RELION](https://relion.readthedocs.io/) (Scheres 2012) `.star` file.

## Basic usage

The structure is the only required setting. Every other setting has a
built-in default:

```bash
specter simulate particles --pdb_source 6bdf --n_particles 16
```

The command fetches [6BDF](https://www.rcsb.org/structure/6BDF) from the PDB,
caches it, and writes `particles/particles.mrcs` and
`particles/particles.star` under the working directory: 16 images of
256 × 256 pixels at 1 Å/pixel, each with its own orientation, defocus and
noise. It takes about five seconds on one NVIDIA L40 once the structure is
cached.

**Requirements.** A CUDA GPU is recommended. The default `device = "cuda"`
falls back to the CPU, with a warning, when no GPU is available, and the run
is then slower. The first run needs network access to fetch the structure.
The default `shtyrov` scattering factors type each atom by its bonded
neighbours and need a Monomer Library to do so completely; without one the
command warns and falls back to per-element factors for the atoms it cannot
type. See
[Installation](../installation.md#monomer-library-for-shtyrov-scattering-factors).

### Running from a config

A TOML config holds the settings once there are more of them than fit on a
command line. `--config` is optional, and any flag given with it overrides
the corresponding field. The example configs are not installed with the
package; they are in the repository under
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs):

```bash
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/particle.toml
specter simulate particles --config particle.toml --n_particles 200
```

`configs/particle.toml` lists every field with its default and a comment, and
is the file to copy and edit. [Configure a run](configuration.md) describes
how configs and flags combine.

The run below, from a checkout of the repository with a fixed seed, takes 3 s
on one GPU:

```bash
--8<-- "docs-includes/cli-guides/particle_stack-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/particle_stack-run.txt"
```

![Sixteen particles written by specter simulate particles with the shipped config, each titled with its defocus.](../assets/images/cli-guides/particle_stack-gallery.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The 16 particles the command wrote, each titled with its own defocus, drawn
from the config's 0.5-1.5 µm range. Each particle sits in box-depth ice among
copies of itself, and the stack is normalized with inverted contrast, so the
particle is light. At the config's 20 e⁻/Å² the particle is barely visible
in a single image; each is low-pass filtered to 15 Å for display.
///

## Common options

- **Specimen**: `pdb_source` (a four-character PDB accession code, fetched
  and cached under `~/.cache/specter/pdb/`, or a path to a local `.pdb` or
  `.cif` file), `assembly` (biological assembly or asymmetric unit),
  `n_pixels` and `pixel_size` for the simulation box, and `ice_thickness`.
  `ice_thickness` sets the depth of the ice column and therefore the
  contrast; it does not change the specimen. Crowding neighbours are placed
  within `crowd_max_distance_z` of the particle, which defaults to the
  template's own depth, so thicker ice adds water above and below the
  neighbour slab and no further neighbours.
- **Microscope**: `voltage`, `dose`, `cs`, `alpha` (amplitude contrast).
- **Sampling**: `defocus`, `shift` (maximum in-plane shift), `n_particles`,
  and `orientation_distribution_path` (see
  [Preferred orientations](#preferred-orientations)).
- **Models**: `scattering_model` (`multislice` is the default and the most
  accurate; `firstborn`, `projection` and `ctf` are faster approximations),
  `noise_model`, and `detector_model`. `none` applies no detector effects,
  `perfect` is an ideal counting detector, and `k3_300kv`, `k3_200kv`,
  `k2_300kv`, `falcon4i_300kv`, `falcon4i_200kv` and `falcon3ec_300kv` apply
  the MTF and DQE(0) of the named camera.
- **Data source**: `cs_path` or `star_path` take the poses and per-particle
  CTF from an existing CryoSPARC (Punjani et al. 2017) or RELION dataset.
  With both unset the stack is synthetic. See
  [Example: matching EMPIAR-11377](#example-matching-empiar-11377).
- **Reproducibility**: `seed` fixes every draw. Each particle's crowding, ice
  and noise come from a generator seeded by the seed and the particle's
  index, so a seeded stack is the same for any `batchsize` and any number of
  devices. An unset seed is drawn and printed.
- **Phase plate**: `phase_shift_rad` with `phase_plate` (`ideal`, `volta` or
  `laser`) and `phase_plate_cuton`.
- **Post-processing**: `normalize_particles`, and `save_exitwaves` or
  `save_clean_exitwaves` to keep the signal before the detector (see
  [Inspecting the forward model](#inspecting-the-forward-model-exit-waves)).
- **Compute**: `device` and `batchsize` (see
  [Devices and batch size](#batch-size)).
- **Job tracking**: `--project` or `--job_id` records the run as a numbered
  job; see [Manage jobs](jobs.md).

The remaining settings (ice model, crowding, envelopes, higher-order
aberrations, potential rendering, numerics) are under `[advanced]` in the
TOML and in the
["Advanced: ..."](../api/cli/simulate.md#specter-simulate-particles-advanced-structure-and-potential)
panels of the [command reference](../api/cli/simulate.md#specter-simulate-particles).

## Micrographs and optics groups

Each particle is drawn on its own by default. In a dataset, the particles of one
micrograph share its defocus and astigmatism, and the micrographs recorded at one
beam shift share their beam tilt, trefoil and tetrafoil. Two settings reproduce this
structure:

```bash
specter simulate particles --config particle.toml --n_particles 8000 \
    --particles_per_micrograph 20 --micrographs_per_optics_group 25 \
    --astigmatism 100,600 --tiltx=-0.0008,0.0008 --trefoil1=-20,20
```

`particles_per_micrograph` gives consecutive particles one draw of `defocus`,
`astigmatism`, `astigmatism_angle` and `phase_shift_rad`, and one
`rlnMicrographName`. `micrographs_per_optics_group` gives consecutive micrographs one
draw of the higher-order aberrations, and so one optics group. The refinements of
[`specter refine ctf`](ctf-refinement.md) can then be tested on a stack whose true
values are known.

## Output: .mrcs + .star

The results are written to `output_dir` as `<filename>.mrcs` (the image
stack) and `<filename>.star`, a RELION 3.1 file (Zivanov et al. 2020) with one row
per particle in its `particles` block. The block holds the pose (`rlnAngleRot`, `rlnAngleTilt`,
`rlnAnglePsi`, `rlnOrigin{X,Y}Angst`), the defocus and phase shift
(`rlnDefocus{U,V}`, `rlnDefocusAngle`, `rlnPhaseShift`), a half-set
(`rlnRandomSubset`, assigned alternately), and two SPECTER-specific columns that
the RELION specification does not cover (`specterDosePerAngstrom`,
`specterCoincidenceRadius`). The `optics` block holds what groups of particles
share: `rlnVoltage`, `rlnSphericalAberration`, `rlnAmplitudeContrast`,
`rlnImagePixelSize`, and, where the simulation has them, beam tilt
(`rlnBeamTilt{X,Y}`), trefoil (`rlnOddZernike`), tetrafoil (`rlnEvenZernike`) and
anisotropic magnification (`rlnMagMat00`–`11`). RELION imports the `.star` file directly, and
[`starfile`](https://github.com/teamtomo/starfile) and
[`mrcfile`](https://github.com/ccpem/mrcfile) read the pair from Python. The
first rows of the `.star` file the run above wrote:

```{ .text .output }
--8<-- "docs-includes/cli-guides/particle_stack-star.txt"
```

## Per-particle sampling ranges

`dose`, `defocus`, `coincidence_radius`, `astigmatism`,
`astigmatism_angle`, `phase_shift_rad`, the beam tilts `tiltx`/`tilty`, and the
higher-order aberrations `trefoil1`/`trefoil2` and
`tetrafoil1`-`tetrafoil4` each take either a single number (constant for
every particle) or a `[low, high]` pair, sampled uniformly per particle:

```toml
[sampling]
defocus = [5000.0, 15000.0]   # Å, sampled per particle
```

```toml
[microscope]
dose = 20.0               # e⁻/Å², constant for every particle
```

On the command line the same fields take a comma-separated string, since a
flag carries one token: `--defocus 5000,15000`. A TOML file accepts that
spelling as well.

## Several structures in one stack

`pdb_source` accepts several models, separated by commas on the command line
or as a list in a config. Each particle is then one of them, and the stack
records which. Such a stack has a known answer against which a method that
sorts particles by structure can be tested.

```toml
[specimen]
pdb_source = ["8b0x", "free_50S.cif"]
pdb_fractions = [0.6, 0.4]
```

`pdb_fractions` gives the share of each model and defaults to equal shares. The
number of particles of each model is that share to the nearest particle, and
their order in the stack is random. In the `.star` file `rlnClassNumber` holds
the model of each particle, counted from 1. Two further outputs describe the
mixture:

| File | Contents |
|---|---|
| `<filename>_structures.json` | The model, share and number of particles of each class number |
| `<filename>_structure_<n>.mrc` | The potential of each model, in volts, in the frame of the poses |

**The models share one frame by default.** Their coordinates are taken as they
stand in the files, and all are centred by the first model. Models superposed
on each other therefore stay superposed. Centring each on itself would shift
the free 50S subunit above by 38 Å against the complete ribosome, and a
classification could find that shift in place of the structural difference. For
unrelated molecules, `pdb_frame = "separate"` centres each on itself. A model
that reaches outside the box is refused, which is the usual sign that files
assumed to be superposed are not.

**Neighbours are mixed in the same shares.** The particles around the central
one are drawn from all the models, at least the largest model's diameter apart
unless `crowd_min_distance` is set.

A particle does not depend on what else the stack contains. With crowding off
and the same seed, it is the image that a stack of its own model alone would hold
at that index.

## Preferred orientations

Particle orientations are uniform over SO(3) by default.
`orientation_distribution_path` replaces that with a viewing-direction
distribution, where the viewing direction is the particle-frame axis that
lies along the beam. Every simulated particle is new: it draws a viewing
direction from the distribution and a uniformly random in-plane angle, while
shifts, defocus and every other imaging parameter are still sampled from the
config. No particle stack or dataset is required.

```bash
specter simulate particles \
    --pdb_source 8b0x \
    --orientation_distribution_path orientations.csv \
    --n_particles 3000
```

The distribution is given in one of three forms, chosen by the file's
extension:

- **A histogram** (`.npy`, `.csv` or `.txt`): a table of particle counts
  binned by the viewing direction `d`. Rows are equal steps of elevation,
  `asin(d_z)`, from -90° to 90°, and columns are equal steps of azimuth,
  `atan2(d_y, d_x)`, from -180° to 180°. Counts are per bin, so a uniform
  distribution has rows proportional to the cosine of the elevation. Any
  number of rows and columns is accepted. These are the axes of the viewing
  direction distribution plot of a CryoSPARC refinement, so counts read off
  that plot can be entered without a change of convention.
- **A CryoSPARC `.bild` file**: the 3D drawing of the viewing direction
  distribution that a CryoSPARC refinement saves beside its plot
  (`J<n>_viewing_direction_distribution_iteration_<k>.bild`, downloadable
  from the job's event log). Each arrow marks a populated direction, and its
  length is proportional to the particle count there. Each draw is spread
  over a cap about its arrow, of radius half the spacing between
  neighbouring arrows.
- **A refinement's particle file**: a CryoSPARC `.cs` file with an
  `alignments3D/pose` column, or a RELION `.star` file with `rlnAngleRot`,
  `rlnAngleTilt` and `rlnAnglePsi` columns. Each simulated particle takes
  the viewing direction of one particle in the file, chosen uniformly with
  replacement, so the distribution is used without binning. Nothing else is
  read from the file.

This differs from `cs_path` and `star_path`, which reproduce a dataset
particle for particle:

| Field | Taken from the file | Particle count |
|---|---|---|
| `cs_path`, `star_path` | Each particle's pose, shift and CTF, and the pixel size, voltage and amplitude contrast | The file's, capped by `n_particles` |
| `orientation_distribution_path` | A viewing-direction distribution to sample | `n_particles` |

The two cannot be combined, and the run prints which applies under
"Sampling poses, defocus, and translations". `specter simulate micrograph`
accepts `orientation_distribution_path` as well and applies it to every
particle in the field of view.

In Python, `read_orientations(path)` reads either form,
`Poses.resample(orientations, n, shift=)` draws the poses, and
`rotations.sample_viewing_direction_histogram(histogram, n)` draws from an
in-memory table.

### Limitations

- The viewing directions are relative to the frame the distribution was
  measured in, which for a refinement is its reference map. The structure
  given as `pdb_source` must be in that frame, as it is when the model was
  fitted into the map. Otherwise the preferred views fall on the wrong faces
  of the particle.
- A particle file gives the empirical distribution, so a file with few
  particles yields few distinct viewing directions. No smoothing is applied.
  A histogram is uniform within each bin, and a `.bild` file is uniform
  within each arrow's cap.
- A refinement's orientations include its own assignment errors and any
  particle selection applied before it.
- Crowding neighbours are drawn from the same distribution, independently
  of the central particle.

## Example: matching EMPIAR-11377

The command below drives `specter simulate particles` from a
[CryoSPARC](https://cryosparc.com/) `.cs` file in place of sampled poses.
`cs_path` reads the pixel size, voltage, amplitude contrast, pose and CTF of
every particle from the file, so the stack reproduces an experimental dataset
particle for particle:

```bash
specter simulate particles \
    --pdb_source 8b0x \
    --cs_path docs-figures/data/empiar-11377-64particles-pdbframe.cs \
    --n_pixels 128 \
    --dose 40 \
    --detector_model falcon4i_300kv
```

The command runs from a checkout of the repository, which holds the `.cs`
file. `--star_path particles.star` in place of `--cs_path` does the same from
a RELION `.star` file, with either the two blocks of RELION 3.1 and later
(`optics` and `particles`; Zivanov et al. 2020) or a single one. The two flags are
mutually exclusive.

`docs-figures/data/empiar-11377-64particles-pdbframe.cs` holds 64 particles
of a refinement of [EMPIAR-11377](https://www.ebi.ac.uk/empiar/EMPIAR-11377/)
(Iudin et al. 2023), a translating 70S ribosome dataset (PDB
[8b0x](https://www.rcsb.org/structure/8B0X); Berman et al. 2000; Fromm et
al. 2023), with their poses in the frame of the atomic model and rescaled to
128 px. The poses must be in the model's frame, as stated under
[Limitations](#limitations): a refinement whose map was not aligned to the
model gives every particle the wrong view, which no statistic over the whole
stack reveals. The matching experimental images are in
`docs-figures/data/empiar-11377-64particles-128px.mrcs`, and
[Simulating a real dataset](../tutorials/real-dataset.md) simulates them at
their refined poses and transfer functions and compares the two:

![EMPIAR-11377 particles (top) and their simulated counterparts at the same poses and defoci (bottom).](../assets/images/tutorials/real_dataset-particles.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Six experimental particles (top) and the same particles simulated at their
refined poses and transfer functions (bottom), low-pass filtered to 12 Å for
display.
///

A quantitative comparison pools 2000 experimental EMPIAR-11377 particles
with 2000 simulated particles, generated with the same `pdb_source` and
physics parameters, into one stack and runs that stack through a single
CryoSPARC 2D Classification job. Simulated particles that match the
experiment are sorted into the same classes as the experimental particles, in
similar proportion per class. This holds across nearly all 50 classes:

![Per-class particle counts from a CryoSPARC 2D Classification job run on a pooled real+simulated EMPIAR-11377 stack, split by source.](../assets/images/particle-stack-empiar-11377-2d-classes.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Per-class particle counts from a CryoSPARC 2D Classification job run on a pooled real+simulated EMPIAR-11377 stack, split by source.
///

The classification itself requires CryoSPARC and is not reproducible from the
repository alone. Its per-particle class assignments are committed as
`docs-figures/data/empiar-11377-mixed-2dclasses.csv`, and
[`docs-figures/particle_stack_empiar_11377.py`](https://github.com/joelyeois/specter/blob/main/docs-figures/particle_stack_empiar_11377.py)
regenerates both figures from them. To derive a simulation config for a full
experimental particle set, see
[Match an experimental dataset](dataset-twin.md).

## Inspecting the forward model (exit waves)

`save_exitwaves = true` also writes the exit wave of the full specimen, the
complex wave leaving the volume before the transfer function and the detector
are applied. `save_clean_exitwaves = true` writes the exit wave of the
specimen alone: the particle and its crowding neighbours
without ice, without absorption, and without radiation damage, which serves
as the reference those effects are measured against. Each complex wave is
written as a magnitude/phase pair of stacks alongside the usual output:

- `<filename>_exitwave_magnitude.mrcs` and `<filename>_exitwave_phase.mrcs`
- `<filename>_clean_exitwave_magnitude.mrcs` and
  `<filename>_clean_exitwave_phase.mrcs`

They allow the signal before the aberration and detector stages to be
inspected and compared without a second run.

## Devices and batch size { #batch-size }

The default `device = "cuda"` uses the GPU when there is one and falls back
to the CPU, with a warning, when there is not. An explicit index names
particular hardware: `"cuda:0"` or `"0,1"` fails if that hardware is absent.
A comma-separated list of GPU indices (`"0,1,2,3"`) splits the stack across
the devices, one worker process each, and a seeded stack is the same on any
number of devices.

`batchsize` is the number of particles per forward pass. It affects speed and
peak memory only, and never the images. The default, `"auto"`, is sized from
the memory free on the device and the box size, and the command prints the
value it chose:

```
batchsize='auto' -> 2 particle(s) per pass (~3.2 GiB estimated peak, 42.5 GiB free on cuda:0)
```

An integer pins it. [Performance and memory](performance.md#particle-stacks)
describes how `"auto"` is chosen, how the stack is divided among devices, and
the host memory of the output stage.

## Absorption, radiation damage and solvent motion

The Absorption panel of the command, together with the exposure fields
below, controls how the simulation removes electrons from the image and how
it treats the specimen and the solvent under the electron dose. Every field
is off by default, and the defaults reproduce the amplitude-contrast model.

- **Absorption**: `absorption_model` selects where the imaginary potential
  comes from. The default, `"alpha"`, scales the real potential by the
  amplitude-contrast ratio `alpha`. `"inelastic_mfp"` instead derives it per
  material from a measured inelastic mean free path: `inelastic_mfp_solvent`
  for the ice (unset takes the measured value for the run's voltage, 3950 Å
  at 300 kV (Rice et al. 2018) and 2030 Å at 120 kV (Grimm et al. 1996), and
  an estimate with a warning elsewhere)
  and `inelastic_mfp_specimen` for the particle (unset gives the particle
  the ice's value, so it carries no absorption contrast; 2460 Å is the
  derived value for protein at 300 kV). `alpha` is then set to 0, including
  the value read from a `.cs`/`.star` file and the one written to the output
  `.star`. `objective_aperture` (semi-angle in mrad, unset by default)
  additionally charges the elastic scattering beyond the aperture as
  absorption, and requires `absorption_model = "inelastic_mfp"`.
  `"inelastic_mfp"` is not available with `scattering_model = "ctf"`. See
  [Scattering](../concepts/scattering/index.md#mean-free-path-absorption-support).
- **Dose weighting**: `dose_weights_path` points at a `(n_frames, n_bins)`
  `.npy` of an exposure filter's per-frame weights, such as CryoSPARC's
  `refm_empirical_dw.npy`, and requires `n_frames`. The frames are then
  summed in Fourier space under those weights rather than equally, which
  leaves the signal unchanged and raises the noise floor toward Nyquist as a
  signal-preserving dose weighting does in real data.
  `dose_weights_max_frequency` is the frequency, in 1/Å, of the last weight
  bin; unset derives it from the motion-correction job's own files, since
  the pixel size alone does not determine it.
- **Radiation damage**: with `dose_envelope = true`, the Grant & Grigorieff
  (2015) envelope acts on the transfer function by default
  (`dose_envelope_target = "transfer_function"`), which fades the solvent
  together with the particle. `dose_envelope_target = "specimen"` instead
  damages the particle's own potential, and those of its crowding
  neighbours, before the ice is added, so the water keeps its structure.
  The occupancy that decides how much ice each voxel receives takes the
  same envelope, so the particle's contrast against its solvent fades as
  measured. See [Aberrations](../concepts/aberrations.md#envelopes).
- **Solvent motion**: `ice_motion_variance` is the beam-induced displacement
  of the water per axis, in Å² per e⁻/Å² (McMullan et al. 2015 measured
  0.38 at 300 kV). The ice fluctuation is filtered to what survives the
  summed exposure, frame weights included, and its mean is kept. Unset, the
  ice is frozen. One filter serves the whole ice canvas, so the dose must be
  a single value rather than a range. With `dose_envelope` on it requires
  `dose_envelope_target = "specimen"`, since an envelope on the transfer
  function would fade the solvent a second time. See
  [Ice structure](../concepts/ice.md#the-solvent-under-exposure).

Specimen damage and solvent motion filter the complete 3D field; their memory
cost is described under
[Performance and memory](performance.md#damage-and-solvent-motion-filters).

## Using it from Python

`run_particle_stack(config)` (`specter.pipelines`) is the function the
command calls. It takes a `ParticleStackConfig`, built directly or loaded
with `specter.config.load_config`. For composing the forward model's modules
by hand, for example to substitute an aberration model, see
[Composing a forward model by hand](../tutorials/custom-forward-model.md).
For the same workflow written with the `specter.imaging` objects, see
[Particle stacks](../walkthrough/particle-stacks.md).

## See also

- [Match an experimental dataset](dataset-twin.md): deriving a simulation
  config from an experimental particle set.
- [Build an ice library](ice-cache.md): `ice_model` options and `IceBank`.
- [Performance and memory](performance.md): batch size, multiple GPUs and
  memory.
- [Configure a run](configuration.md): how configs and flags combine.
- [Manage jobs](jobs.md): recording runs under a project name.
- [Pipeline overview](../concepts/pipeline-overview.md): how this fits
  into the rest of the forward model.

## References

- Berman, H. M., Westbrook, J., Feng, Z., Gilliland, G., Bhat, T. N.,
  Weissig, H., Shindyalov, I. N., & Bourne, P. E. (2000). The Protein Data
  Bank. *Nucleic Acids Research*, 28(1), 235–242.
  [doi:10.1093/nar/28.1.235](https://doi.org/10.1093/nar/28.1.235)
- Fromm, S. A., O'Connor, K. M., Purdy, M., Bhatt, P. R., Loughran, G.,
  Atkins, J. F., Jomaa, A., & Mattei, S. (2023). The translating bacterial
  ribosome at 1.55 Å resolution generated by cryo-EM imaging services.
  *Nature Communications*, 14(1), 1095.
  [doi:10.1038/s41467-023-36742-3](https://doi.org/10.1038/s41467-023-36742-3)
- Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
  single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
  *eLife*, 4, e06980.
  [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)
- Grimm, R., Typke, D., Bärmann, M., & Baumeister, W. (1996). Determination
  of the inelastic mean free path in ice by examination of tilted vesicles and
  automated most probable loss imaging. *Ultramicroscopy*, 63(3–4), 169–179.
  [doi:10.1016/0304-3991(96)00035-6](https://doi.org/10.1016/0304-3991(96)00035-6)
- Iudin, A., Korir, P. K., Somasundharam, S., Weyand, S., Cattavitello, C.,
  Fonseca, N., Salih, O., Kleywegt, G. J., & Patwardhan, A. (2023). EMPIAR:
  The Electron Microscopy Public Image Archive. *Nucleic Acids Research*,
  51(D1), D1503–D1511.
  [doi:10.1093/nar/gkac1062](https://doi.org/10.1093/nar/gkac1062)
- McMullan, G., Vinothkumar, K. R., & Henderson, R. (2015). Thon rings from
  amorphous ice and implications of beam-induced Brownian motion in single
  particle electron cryo-microscopy. *Ultramicroscopy*, 158, 26–32.
  [doi:10.1016/j.ultramic.2015.05.017](https://doi.org/10.1016/j.ultramic.2015.05.017)
- Punjani, A., Rubinstein, J. L., Fleet, D. J., & Brubaker, M. A. (2017).
  cryoSPARC: Algorithms for rapid unsupervised cryo-EM structure
  determination. *Nature Methods*, 14(3), 290–296.
  [doi:10.1038/nmeth.4169](https://doi.org/10.1038/nmeth.4169)
- Rice, W. J., Cheng, A., Noble, A. J., Eng, E. T., Kim, L. Y., Carragher, B.,
  & Potter, C. S. (2018). Routine determination of ice thickness for cryo-EM
  grids. *Journal of Structural Biology*, 204(1), 38–44.
  [doi:10.1016/j.jsb.2018.06.007](https://doi.org/10.1016/j.jsb.2018.06.007)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach to
  cryo-EM structure determination. *Journal of Structural Biology*, 180(3),
  519–530.
  [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of
  high-order aberrations and anisotropic magnification from cryo-EM data sets
  in *RELION*-3.1. *IUCrJ*, 7(2), 253–267.
  [doi:10.1107/S2052252520000081](https://doi.org/10.1107/S2052252520000081)
