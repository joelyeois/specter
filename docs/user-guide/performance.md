# Performance and memory

This page collects the timing and memory behaviour of the simulation and
build commands: what each compute setting bounds, the measurements behind the
defaults, and where the remaining limits are. The command guides state only
the settings a first run needs and link here for the rest.

All measurements were taken on NVIDIA L40 cards (46 GB) in a host with an AMD
EPYC 7763 (128 threads) and 503 GB of RAM. Absolute times are specific to that
hardware. The scaling with box size, voxel size and cell size is the part that
transfers to other machines.

## Measured run times

Each row is a complete command, from process start to exit, including model
loading and the writing of every output, with the structure and ice caches
already populated. Times are the mean of three runs on one otherwise idle
GPU, after one untimed run. The device peak is the sampled `nvidia-smi` total
for the process, which includes the CUDA context and the allocator's cache;
the host peak is the maximum resident set size.

| Command | Workload | Wall time | Device peak | Host peak |
|---|---|---|---|---|
| `simulate particles` | `configs/particle.toml`, 100 particles of 256 px at 1 Å | 21 s | 3.5 GiB | 1.8 GiB |
| `simulate particles` | 100 particles of 512 px at 0.731 Å in 1250 Å of ice (1709 slices), crowded, damaged, with inelastic absorption and a 40-frame detector | 185 s | 16.5 GiB | 2.5 GiB |
| `simulate particles` | the same, with `slice_thickness = 2.924` | 117 s | 16.5 GiB | 2.5 GiB |
| `simulate micrograph` | `configs/micrograph.toml`, 4096 px, 500 Å of ice | 55 s | 15.4 GiB | 4.6 GiB |
| `simulate tiltseries` | `configs/tiltseries.toml`, 61 tilts of a 300 × 1200 × 1200 tomogram at 5 Å | 321 s | 15.5 GiB | 15.1 GiB |
| `build tomogram` | the `configs/tomogram.toml` scene over 1500 × 6000 × 6000 Å at 10 Å | 44 s | 4.3 GiB | 4.4 GiB |
| `build tomogram` | the same at 5 Å | 73 s | 9.5 GiB | 4.6 GiB |
| `build tomogram` | the same at 2 Å (one run) | 410 s | 9.1 GiB | 94.2 GiB |

The second particle row is the EMPIAR-11377 dataset twin
([Simulate a dataset twin](dataset-twin.md)), with poses and defoci read from
the experimental particles.

### Comparison with Parakeet

The same 100 particles were simulated with Parakeet 0.6.8 (Parkhurst et al.
2021) at the same poses, defoci, pixel size, box and ice thickness, with its
ice, radiation-damage, zero-loss inelastic and detector DQE models enabled,
one particle at a time on one GPU, and the sample rebuilt in every run. Three
runs on separate days took 269 to 274 s, at 0.5 GiB of device memory and
0.5 GiB of host memory.

| Program | Slice thickness | Wall time |
|---|---|---|
| SPECTER | 0.731 Å, one voxel (the default) | 185 s |
| SPECTER | 2.924 Å | 117 s |
| Parakeet 0.6.8 | 3 Å (its default) | 269–274 s |

At its default slice thickness SPECTER propagates four times as many slices
as Parakeet and completes the run in 0.68 of the time; at a comparable slice
thickness it takes 0.43 of the time. The 2.924 Å slices change the twin's
noise-free images by 1.1% of their contrast (see
[Slice thickness](../concepts/scattering/multislice.md#slice-thickness-slice_thickness)). The two programs model
the acquisition differently, so the comparison is of the time each takes for
its own model of the same particles. SPECTER's model of this row includes
explicit water molecules, neighbouring copies of the particle, specimen damage
by the accumulated dose, absorption from inelastic mean free paths and
coincidence loss over 40 detector frames. Memory favours Parakeet: SPECTER
holds a 2048² propagation grid (the padded box at twofold oversampling) and
the template's posed fields.

## Particle stacks

### Batch size

`batchsize` is the number of particles that go through the forward model at
once. It affects speed and peak memory only, and never the images. The default
is `batchsize = "auto"`, which takes the smaller of two bounds:

- **What fits.** The memory free on `device` at run time, against the
  FFT-padded volume the box size implies. A 256-pixel box with
  `pad_fft = true` holds 512 × 512 × 256 volumes, not 256³.
- **What is worth batching.** Batching amortises the fixed cost of a forward
  pass until a single pass saturates the device. Beyond that point a larger
  batch consumes memory in proportion to its size without reducing the time
  per particle.

The box size decides which bound applies. At a 256-pixel box one particle
covers 67 million padded voxels and saturates a current GPU on its own, so
`"auto"` resolves to 2. At a 64-pixel box a particle covers 1 million, and
batching is worth roughly a factor of two. The command prints the chosen value
at the start of generation:

```
batchsize='auto' -> 2 particle(s) per pass (~3.2 GiB estimated peak, 42.5 GiB free on cuda:0)
```

An estimated peak far below the free memory, as here, means the saturation
bound applies: a larger batch would not run faster.

An integer pins the batch size. Pinning is appropriate when benchmarking, when
sharing a GPU with a job that will grow after SPECTER has taken its reading,
and on the CPU under a Slurm `--mem` limit, since the CPU reading is the
host's and not the cgroup's. The estimate is conservative; `specter.memory`
documents both bounds and their measured basis.

### Multiple GPUs

A comma-separated `device` list (`"0,1,2,3"`) cuts the stack into one
contiguous range of particle indices per device. Each range runs in its own
spawned worker process, which writes `particle_shard_<k>.pt`, and the shards
are read back and joined in particle order. Every particle draws from its own
seed, so a seeded stack is the same on any number of devices. With
`batchsize = "auto"`, every worker uses the same batch size, sized to the GPU
in the pool with the least free memory.

### Output memory

Output batches are copied into preallocated host stacks, and per-particle
normalization runs in bounded chunks with the same background mask and
statistics, so host memory for a large stack does not depend on the batch size
and the simulation precision is unchanged. Multi-GPU generation reassembles
one shard at a time. The
[output-memory comparison](../assets/particle-output-memory/README.md) gives
the measured GPU and host memory, timings, and matched image and Fourier
checks.

### Damage and solvent-motion filters

Specimen damage (`dose_envelope_target = "specimen"`) and solvent motion
(`ice_motion_variance`) filter the complete 3D field. Large fields use bounded
FFT and weighting batches, which limits GPU scratch memory at the same
resolution, dose and frame count. The
[dose-damage memory comparison](../assets/dose-damage-memory/README.md) gives
the measured timing and memory and the remaining limits.

## Micrographs

### Slab-wise assembly

The specimen is not assembled whole. The copies' positions and orientations
and the ice's tiles are drawn first. The volume is then built one z-slab at a
time on the device: each slab's copies are stamped, its ice is splatted,
convolved and weighted by the occupancy of the copies, and the slab is
propagated as soon as it is complete (`Field.scatter`). Peak device memory is
therefore a few slab canvases and the propagating wave. The host holds the ice
tiles within reach of the current slab and not the volume, which at
500 × 4096 × 4096 voxels would be 33.5 GB in float32. The exit wave equals the
one the assembled volume gives. A micrograph of `configs/micrograph.toml`
takes 55 s at a peak of 15.4 GiB of device memory and 4.6 GiB of host memory
([Measured run times](#measured-run-times)).

The following settings act on the whole volume: saving the clean exit waves,
the dose envelope on the specimen (`dose_envelope` with
`dose_envelope_target = "specimen"`), solvent motion (`ice_motion_variance`),
a spatially varying mean-free-path absorption field (`inelastic_mfp_specimen`,
or `inelastic_mfp` under an ice profile), an objective aperture, a padded FFT
canvas (`pad_fft`), and `ice_model = "random"`. With any of them the volume is
assembled in host memory, with every voxel operation still on the device one
slab at a time, and the multislice streams it to the device one slice at a
time. The result is the same, at a host-memory cost of the volume.

The absorption and exposure settings add the following:

- With `absorption_model = "inelastic_mfp"`, no `inelastic_mfp_specimen` and a
  flat slab of ice, the absorption is a uniform attenuation of the exit wave
  and adds no memory. A specimen mean free path, or an `ice_profile` other
  than a flat untilted slab, needs a second canvas the size of the specimen.
- With `dose_envelope_target = "specimen"`, the ice is blended into a copy of
  the undamaged specimen, so assembly holds a second canvas and the specimen's
  occupancy at half precision.
- With `ice_motion_variance`, the ice is built into a second host canvas and
  filtered there before it is blended.

### Crowding chunk size

`crowd_chunk_size` is the number of crowding duplicate volumes rotated in one
batch. It is not a count of z-slices: each duplicate is a full copy of the
particle template, rotated into its own orientation before it is stamped into
the canvas, and rotating one needs a sampling grid three times its size. A
micrograph places hundreds of duplicates.

The default of 1 is also the fastest setting. Wall time is flat in this
parameter at micrograph scale while peak memory grows linearly with it. A
different value also changes the order in which duplicates are summed into the
canvas, which perturbs the result at the level of float rounding. The setting
affects specimen construction only; the multislice propagation has its own
chunking, which is not a config field.

### Micrographs on several GPUs

`device = "0,1,2,3"` divides the micrographs of a run among the listed GPUs.
A single micrograph is not divided: it needs its own ice and crowding drawn
between forward passes (`Field.draw`), and at `micrograph_size` it is already
the unit of work that fills a GPU. Each GPU runs in a process of its own and
takes the next micrograph not yet started. A micrograph is drawn from the
run's seed and its index, so the result does not depend on which GPU makes it,
to the run-to-run variation of the simulation itself: two runs on one GPU
differ by one count on about 0.01% of the pixels, and two runs on one GPU and
on four differ by the same.

Eight micrographs of `configs/micrograph.toml` (4096 px, 500 Å of ice) took
the following times, for the whole command:

| 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|
| 362 s | 198 s | 111–122 s |

A micrograph takes 44 s on any number of GPUs, and the host load stays below
a fifth of its threads, so the GPUs do not contend for the host. The time
follows the number of micrographs each GPU makes, plus two fixed costs: about
14 s outside generation (process start, the template, the ice library and the
output), and 7–13 s for each worker process to start before its first
micrograph. Eight micrographs on four GPUs are two per GPU, so these fixed
costs are about a fifth of the time; a run with more micrographs per GPU
approaches a speedup equal to the number of GPUs.

### Cost of an ice profile

`nz` has to hold the deepest part of the film, and multislice runs one
full-plane FFT per slice whatever the slice contains. A 250–900 Å wedge
therefore costs the same as a uniform 900 Å slab over the whole field.
`pad_fft = true`, which a wedge needs (see
[Ice thickness profiles](micrograph.md#ice-thickness-profiles)), quadruples
the propagation memory.

## Tilt series

The command collects exit waves only when `save_exitwaves = true`, and it does
not retain the noiseless image stack. In the Python API the three stacks are
successive steps of one chain: `TiltSeries.scatter(i)` returns tilt `i`'s exit
wave, `ExitWave.intensity` its noiseless image, and `Image.detect` the
detected one, so a caller keeps only what it needs. `TiltSeries.scatter`
propagates the padded volume itself and not a copy of it. The
[tilt-series memory comparison](../assets/tiltseries-memory/README.md) gives
the measured GPU memory, timings, and matching image and Fourier figures.

The ice is drawn one layer of tiles at a time. The random draws of every tile
(the library configuration, the centre of its crop and its rotation) are
made first, in a fixed order, so the molecules do not depend on the layering.
A layer's molecules are generated when the first slab that reads them is
blended, and released after the last. For the shipped 61-tilt series of a 5 Å tomogram,
whose ice holds 1.8 × 10⁹ water molecules, the host peak is 15 GiB; generating
every molecule at once holds 88 GiB. Seam relaxation (`relax_steps > 0`)
couples the whole canvas and still generates it at once.

Three settings trade accuracy or memory against time:

| Setting | Cost |
|---|---|
| `pad_fft = false` | Saves 5–9% per tilt and darkens the edges of the high tilts; a uniform slab at 60° images 16% off flat there. |
| `interpolation = "linear"` | Takes about 0.6 of the time per tilt of the default `"cubic"`, and keeps 0.52 of the power of exact sampling at a period of 2.5 voxels where cubic keeps 0.90. |
| `dose_envelope_target = "specimen"` | Holds the specimen's contrast as its 3D spectrum: four resident volumes instead of one, and an inverse transform per tilt (0.03 s on a GPU at 200 × 576 × 576 voxels). See [Specimens larger than the device](#specimens-larger-than-the-device). |

The shipped tomogram at 5 Å (300 × 1200 × 1200 voxels) builds in 50 s, and its
41-tilt series takes 5 min 28 s on one GPU; see
[Generate a tilt series](tilt-series.md).

### Several GPUs

`device = "0,1,2,3"` divides a tilt series among the listed GPUs. The series is
prepared once, on the first of them. Each GPU then runs in a process of its
own with a replica of the series, which shares the fields it only reads
through host shared memory and renders its own volume for each exposure. The
processes take the next tilt not yet started until none remain, so that the
slower high tilts are spread among them. Every tilt is rendered for its own
exposure and its noise is drawn from the run's seed and the tilt's index, so
the series is identical to the bit to the one a single GPU makes. The fields
are placed on each GPU as for one
([Specimens larger than the device](#specimens-larger-than-the-device)), so
every GPU needs room for the volume and its absorption field.

The generation phase, which follows the preparation and is the part that is
divided, took:

| Specimen | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| Shipped tomogram, 300 × 1200 × 1200 at 5 Å, 41 tilts | 270 s | 151 s | 85 s |
| 640 × 1280 × 3086 at 3.4 Å, damaged, 21 tilts | 464 s | | 160 s |

The second specimen uses the settings of the table in the next section. The
four-GPU runs fall short of a fourfold speedup by the start of the processes
and the copy of the fields into shared memory. Threads in one process scale
worse: a tilt launches many small kernels from Python, which one interpreter
serialises, and four GPUs took 170 s on the shipped tomogram against 149 s for
two.

### Specimens larger than the device

A damaged specimen in ice with `absorption_model = "inelastic_mfp"` holds five
fields the size of the padded volume: the volume, its absorption field, the
specimen's half-spectrum, the scratch half-spectrum of its inverse transform,
and the solvent remainder that each tilt's damaged specimen is added to. The
propagator reads the first two at every slice. The other three are read once
per tilt, when that tilt's damaged volume is rendered.

The fields are placed on the device in that order of use, as many as fit
beside a reserve for the propagation. The rest stay in host memory. The
spectrum leaves the device first, then the solvent remainder, then the scratch.
A field in host memory is streamed through the device in blocks of about 2²²
elements, so the inverse transform still runs on the device. Its cost per
tilt is one transfer of the field, or two for the scratch. An out-of-memory
error during a tilt moves the next field to the host and repeats the tilt.
The images do not depend on the placement: each block is the same batch of
transforms as in the resident computation, and the exit waves are identical
to the bit.

The following times per tilt are for the settings of a thick cellular
specimen: multislice with `oversample = 2`, `pad_fft`, cubic interpolation,
GD ice, `inelastic_mfp` absorption, and the dose envelope on the specimen. The
field is 1200 px at 3.4 Å per voxel and the tilts span ±60°. The specimen is
padded to the tilt range, so a deeper input volume is also wider in X.

| Padded volume (Z × Y × X) | Field size | On the device | 0° | −3° | 60° |
|---|---|---|---|---|---|
| 416 × 1280 × 3110 | 6.2 GiB | all five | 9.9 s | 5.8 s | 23.9 s |
| 656 × 1280 × 3526 | 11.0 GiB | volume, absorption, scratch | 15.0 s | 12.1 s | 34.4 s |
| 916 × 1280 × 3976 | 17.4 GiB | volume, absorption | 23.4 s | 20.0 s | 44.1 s |

The first tilt includes placing the fields on the device, 4–5 s. Without
streaming, the 656-slice specimen moved every field to the host once they no
longer fitted together. Its tilts then took 34 s at 0° and 165 s at −3°. The
propagator copies to the device the bounding box of each tilted slice of a
host-resident volume. That box spans much of the volume at high tilt, so the
time grows with the tilt angle. This remains the behaviour when the volume and
its absorption field do not fit on the device together, and a warning is
issued.

## Tomogram specimens

### Voxel size against time and memory

The benchmark builds one specimen at the field of view of
`configs/tomogram.toml` (1500 × 6000 × 6000 Å) at three voxel sizes, so that
only the voxel grid changes between runs. The specimen holds one vesicle
membrane, the target species `1bxn` × 20, and `filler_from_pei2016` (20
species sharing an occupancy-fraction budget of 0.5).

![Same field of view rendered at voxel_size = 10, 5, and 2 Å/voxel: a sum Z projection of each output volume, showing the same membrane and densely crowded protein layout at increasing voxel resolution.](../assets/images/tomogram-benchmark-projections.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The same field of view built at `voxel_size` = 10, 5 and 2 Å/voxel, each shown
as the sum projection of its volume along z.
///

| `voxel_size` (Å/voxel) | Shape (Z, Y, X voxels) | Wall time | GPU peak | RAM peak |
|---|---|---|---|---|
| 10 | 150 × 600 × 600 | 14 s | 1.89 GB | 4.12 GB |
| 5  | 300 × 1200 × 1200 | 22 s | 5.76 GB | 4.10 GB |
| 2  | 750 × 3000 × 3000 (6.75 × 10⁹ voxels) | 199 s | 5.37 GB | 89.66 GB |

At 10 Å and 5 Å a run is dominated by species packing and the membrane phase,
and the canvas is small. At 2 Å the wall time is 9 times the 5 Å figure and
host memory reaches 90 GB. The density volume alone is 27 GB at 6.75 × 10⁹
voxels, which exceeds half of the device's free memory, so
`accumulator_device = "auto"` places the shared canvas tensors in host memory.
The GPU peak is lower at 2 Å than at 5 Å for the same reason: the canvas is no
longer on the device, which then holds only the per-instance rendering buffers
and the membrane geometry.

**Time at 2 Å.** The membrane phase takes 8 s. The cytosol species phase,
which packs and renders 21,741 instances, takes 1 min 56 s: the 20 targets
pack in under a second, and the filler packs in 9 s and renders in 1 min 8 s.
Writing the 27 GB volume accounts for most of the remaining minute. The 21
structures load in under a second from the parsed-structure cache; a cold
cache adds the downloads and a one-time parse (see
[Manage the PDB cache](cache.md)).

**Memory at 2 Å.** The host peak is set by the volume-sized arrays the build
holds at once. Each float32 or int32 array is 27 GB and each boolean mask
6.75 GB. The build holds three canvases (the density, the protein instance
labels and the membrane shell labels) and the shell/lumen/cytosol partition as
one uint8 code per voxel. These total 88 GB. A carbon film adds its footprint
as a boolean mask, for 95 GB.

**Packing.** At 5 Å the packer places 18,724 filler instances to 35.9%
occupancy in 6 s, and rendering them takes 3 s of the 22 s run. Rendering is
dominated by per-species template construction and changes little with the
instance count. At this density random sequential addition rejects about
99.8% of placement attempts, so the cost of a rejection sets the cost of
packing. The packer tests a sparse sample of a candidate's footprint voxels
first. The test is exact: a sampled voxel is a footprint voxel, so finding it
occupied is a clash. Only a candidate that passes the sample is compared in
full.

At 2 Å the collision grid would hold 6.75 × 10⁹ voxels, beyond the budget that
`packing_voxel_size` enforces, so packing runs on a 4 Å grid while rendering
stays at 2 Å. The switch is automatic. A coarser collision grid represents
each molecule less precisely and so packs slightly less densely.

**Membranes.** The membrane geometry does not grow with the voxel grid. Its
signed distance is held on a 10 Å grid at every `voxel_size`, and the bilayer
is rendered only in the blocks of the volume that a membrane crosses (see
[Geometry](../concepts/membrane-shape/geometry.md#narrow-band-rendering)).

**Method.** Each resolution ran once, in its own subprocess, on one idle L40
with `accumulator_device = "auto"`, `render_workers = "auto"` and
`render_chunk_size = 64`, with picks and segmentation output turned off. Wall
time is the `run_build_tomogram()` call, excluding CUDA context
initialisation. GPU peak is `torch.cuda.max_memory_allocated()` plus what
CuPy's pool holds when the run ends; the pool held nothing, so the transient
memory of the membrane distance transform is not in the figure. RAM peak is
the maximum resident set size reported by `/usr/bin/time -v`. The figures are
single runs and not averages.
[`docs-figures/build_tomogram_benchmark.py`](https://github.com/joelyeois/specter/blob/main/docs-figures/build_tomogram_benchmark.py)
reproduces them and writes its scratch output outside the repository.

At 2 Å the three label volumes add about 40 GB of output to the 27 GB density
volume. With labels, the shipped config at 5 Å writes 4.3 GB (see
[Build a tomogram specimen](build-tomogram.md#output-picks-segmentation)).

### Compute settings

`configs/tomogram.toml` sets `render_workers = "auto"`,
`accumulator_device = "auto"` and `render_chunk_size = 64`, and these suit
most runs.

- **`render_workers`**: the number of PDB species fetched and rendered
  concurrently. `"auto"` is `min(n_species, 8)`. At this worker count the
  choice of device has little effect on the wall time.
- **`accumulator_device`**: the device of the shared canvas tensors, separate
  from `device`, which remains the compute device. `"auto"` estimates the
  canvas memory and uses host memory when the canvas would not fit in half of
  the device's free memory.
- **`render_chunk_size`**: the number of instances of one species rotated per
  GPU batch. It matters once a filler species reaches hundreds of instances,
  where a single unchunked batch can exceed 8 GB.
- **`device`**: a comma-separated list of GPU indices pools those devices for
  concurrent per-species rendering. The first entry is the primary device for
  everything else. Packing runs on the CPU.

The command releases each membrane's dense geometry field after generating its
density and transmembrane proteins. Python callers can retain the fields for
inspection: `TomogramSpecimenGenerator` defaults to
`retain_membrane_fields=True`. The
[tomogram memory comparison](../assets/tomogram-memory/report.md) gives GPU
memory measurements, output checks and Fourier figures for the shipped config.

### Widened volumes

A volume built with `max_tilt_angle` is wider than its field of view, and
build time and memory grow with the volume: by a factor of 2.6 for a
300 × 1200 × 1200 field widened for 60° (see
[Building for a tilt series](build-tomogram.md#building-for-a-tilt-series)).

## Ice libraries

### Cost of a configuration

Each configuration first runs the ML-BOP anneal (`GradientSKIcemaker.anneal`;
see [Ice structure](../concepts/ice.md#annealing)) and then the L-BFGS
optimisation against the structure factor. At the default \(n = 256\),
\(dx = 1.0\) Å (527,178 molecules):

| Stage | Time on one L40 |
|---|---|
| One anneal step | about 8 ms |
| The default 8071 anneal steps | about 70 s |
| The anneal with its relaxations | 80 to 95 s |
| A whole configuration | 2.2 to 2.5 min |

The anneal's cost is linear in the number of molecules and in
`anneal_cool_steps`: halving the cooling halves the anneal time and leaves
fewer molecules four-coordinated. The bundled library of 20 configurations
took 0.73 GPU-hours on two L40s; each configuration ran to the 250-step
ceiling in 2 min 07 s to 2 min 17 s, of which about 1 min 17 s is the anneal.

Cost rises steeply with the cell. The number of water beads grows as \(n^3\)
at fixed `dx`, and the ML-BOP three-body term grows with the number of
neighbour triplets among them. `--dx` sets the grid on which the \(S(k)\) loss
is evaluated, and every loss evaluation transforms that whole grid, so a finer
`dx` at fixed `n` shrinks the physical cell and the bead count while the
transform stays the same size. Reaching the bundled 256 Å cell at `dx = 0.25`
requires `--n 1024`, a transform 64 times larger than the default.
`docs-figures/ice_cache_timing.py` measures either scaling (`--sweep cell`,
`--sweep dx`) on the hardware at hand, and each configuration's `wall_time`,
`recipe.anneal_wall_time` and `n_steps_actual` are collected into the
library's `manifest.json`.

### ML-BOP kernels

On CUDA, the anneal, its relaxations and the ML-BOP term of the optimisation
evaluate the potential (Chan et al. 2019) with Triton kernels
(`specter.ice._mlbop_triton`). One GPU program per molecule loads its
neighbours, forms every bond angle in registers, and writes its energy and
analytic forces. A cell-list search builds the neighbour table. At 527,178
molecules an energy-and-force evaluation takes 5 ms and a neighbour search
12 ms, and the forces equal the autograd ones to float32 precision. Over the
default anneal the cell is searched 876 times with the anneal's 2 Å Verlet
skin.

The torch implementation is the fallback on the CPU and in cells narrower than
three neighbour-list cutoffs. It takes 25 ms per evaluation and 70 ms per
search at the same size, and 7.2 min per configuration against 2.2 to 2.5 min.
The two paths reach the same quality: on the kernel path, two seeds at the
library geometry gave 75.1% and 75.2% of molecules four-coordinated,
\(-0.4141\) and \(-0.4147\) eV/atom, and raw \(S(k)\) losses of
\(4.9 \times 10^{-8}\) and \(4.1 \times 10^{-8}\).

ML-BOP evaluates only neighbours whose cutoff weight is positive. The Verlet
cache (Verlet 1967) retains a skin beyond the cutoff so that a neighbour can
become active without a new search, and each evaluation removes the skin-only
pairs before it enumerates three-body triplets. The filter does not change the
physical cutoff, the optimisation recipe or any numerical precision. In three
validation builds at the default geometry it reduced peak reserved memory from
10.14 to 5.70 GiB; the
[measurement notes](../assets/ice-active-pairs/README.md) and the
[figure comparison](../assets/ice-active-pairs/ice_comparison.pdf) hold the
timings and spectra, and `uv run python docs-figures/ice_active_pairs.py`
redraws the figures from the committed measurements.

### Coordinate storage

Every configuration wraps its atoms into \([-L/2, L/2)\) for a cell of side
\(L\), and stores each coordinate as a signed 16-bit fixed-point index onto a
uniform grid across that interval. The encoding takes two bytes per coordinate
and has a resolution of \(L / 65534\) everywhere, 0.0039 Å at \(L = 256\) Å.

A `float16` of the same size has relative precision, which does not suit an
absolute quantity: its spacing grows with distance from the origin and reaches
0.0625 Å across the outer octave of a 256 Å cell, which holds half of all
coordinates. Measured on one converged 256 Å configuration:

| Stored as | Coordinate RMS error | \(S(k)\) loss | Rendered potential, relative RMS |
|---|---|---|---|
| float32 (not written) | 0 | 1.2e-4 | 0 |
| float16 | 0.0137 Å | 0.456 | 3.7% |
| fixed-point | 0.0011 Å | 0.0016 | 0.3% |

The rendered difference between the encodings is below shot noise at any
realistic dose: `float16` perturbs the projected phase by 2.9 mrad against a
noise floor of 158 mrad at 40 e⁻/Å². The fixed-point encoding is used because
it preserves the \(S(k)\) agreement that the optimisation produces, at the
same file size.

`IceBank` reads both encodings, keyed on a `coord_encoding` field, so a
library stored as `float16` still loads. The float32 coordinates are not
written, so such a library reaches fixed-point accuracy only by regeneration.

## Matching a dataset

The runtime of `specter match particles` depends on the native box size, the
ice thickness, the absorption settings and the number of GPUs. The two-seed
comparison at the native box is usually most of it, and the optional
`--write_stack` is additional. The run on 64 particles at a 128-pixel box in
[Match an experimental dataset](dataset-twin.md) takes 3 min 24 s on one
NVIDIA L40 shared with other jobs.

Probe simulations are dealt round-robin over the devices named by `device`,
one worker process per device by default (`probe_workers`). Naming several
devices (`--device 0,1,2,3`) shortens a run; additional processes on one GPU
are time-sliced and gain nothing.

With a material-specific `inelastic_mfp_specimen`, multislice keeps the
elastic and absorption fields separate and assembles the complex potential one
slice chunk at a time, which avoids a full complex copy of the volume at the
same numerical precision. The default uniform absorption uses bounded chunks
as well. The
[absorption memory comparison](../assets/match-absorption-memory/README.md)
gives the measured memory, timing and Fourier comparisons, and the
[dose-damage memory comparison](../assets/dose-damage-memory/README.md) covers
the damage and solvent-exposure filters that the probes share with
`specter simulate particles`.

## References

- Chan, H., Cherukara, M. J., Narayanan, B., Loeffler, T. D., Benmore, C.,
  Gray, S. K., & Sankaranarayanan, S. K. R. S. (2019). Machine learning
  coarse grained models for water. *Nature Communications*, 10(1), 379.
  [doi:10.1038/s41467-018-08222-6](https://doi.org/10.1038/s41467-018-08222-6)
- Parkhurst, J. M., Dumoux, M., Basham, M., Clare, D., Siebert, C. A.,
  Varslot, T., Kirkland, A., Naismith, J. H., & Evans, G. (2021). Parakeet: a
  digital twin software pipeline to assess the impact of experimental
  parameters on tomographic reconstructions for cryo-electron tomography.
  *Open Biology*, 11(10), 210160.
  [doi:10.1098/rsob.210160](https://doi.org/10.1098/rsob.210160)
- Verlet, L. (1967). Computer "experiments" on classical fluids. I.
  Thermodynamical properties of Lennard-Jones molecules. *Physical Review*,
  159(1), 98–103.
  [doi:10.1103/PhysRev.159.98](https://doi.org/10.1103/PhysRev.159.98)
