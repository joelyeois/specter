# Build a tomogram specimen

`specter build tomogram` composites a cryo-ET specimen volume from any
combination of: one or more organic membranes, filament species (e.g.
F-actin), gold fiducial beads, a carbon support film, and densely packed
protein species (region-gated to cytosol/lumen when a membrane is present).
It writes a `.mrc` density volume plus
copick-style (Ermel et al. 2026) `.ndjson` ground-truth picks and, by
default, segmentation label volumes. The `.mrc` is directly usable as `specter simulate
tiltseries`'s `--volume_path`. This is the specimen-building half of the
cryo-ET pipeline; see [Generate a tilt series](tilt-series.md) for the
imaging half.

## Basic usage

Every run loads a TOML config first, then applies whatever flags you pass
on the command line as overrides:

```bash
specter build tomogram --config configs/tomogram.toml
```

```bash
specter build tomogram \
    --config configs/tomogram.toml \
    --voxel_size 5.0 \
    --device cuda:0 \
    --output_dir tomograms
```

`configs/tomogram.toml` is the canonical starting point. Copy it and edit
for your own runs. It demonstrates every feature at once (composited
membranes, filaments, exact-count targets, ratio-based filler); the
[command reference](../api/cli/build.md#specter-build-tomogram) documents every
field.

The second command, with a fixed seed, builds the volume below:

```bash
--8<-- "docs-includes/cli-guides/build_tomogram-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/build_tomogram-run.txt"
```

![A slab through the built volume, a zoomed region, and a side view.](../assets/images/cli-guides/build_tomogram-volume.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
A 40 Å slab through z = 239 of the 300 slices, the slice that cuts the most
bilayer, low-pass filtered to 20 Å (top left); the boxed 2000 Å region (top
right); and a 400 Å slab along the dashed line seen from the side, with z
running down (bottom). Bilayers are dark outlines, here a vesicle at the
left edge and a mitochondrion with its cristae at the centre, and the
microtubules are straight rods, with the protein fill packed around them.
In the side view both organelles on the dashed line run into the face of
the slab at the bottom of the panel.
///

## What you'll usually tune

- **Box size**: `target_shape` (Z, Y, X voxels) and `voxel_size` (Å/voxel).
  `max_tilt_angle` widens the volume around that box for a tilt series; see
  [Building for a tilt series](#building-for-a-tilt-series).
- **Protein species**: `[[targets]]` (exact `n_copies` each, always
  exported to picks) and `[[filler]]`/`filler_from_pei2016`/
  `filler_from_cryoetsim` (packed around targets up to
  `filler_occupancy_fraction`, also exported to picks by default). See
  [Placement order & regions](#placement-order-regions) below.
- **Membranes**: `[[membrane]]` entries: `kind` (`"vesicle"`,
  `"tubules"`, `"cisterna"` or `"mitochondrion"`), that kind's settings
  (`radius`, `length`, `lumen_width` and so on, each a number or a
  `[low, high]` range drawn per copy; omit them for defaults sized to the
  box), and `n_copies` for several independently drawn and placed copies.
  [Organelle kinds](../concepts/membrane-shape/organelles.md) lists every
  setting.
- **Filaments**: `actin` (quick built-in F-actin preset) or hand-written
  `[[filaments]]` entries for other single-strand species.
- **Microtubules**: `[[microtubules]]` entries: real 13-protofilament tubes
  with a lumen and an A-lattice seam (`n_protofilaments`, `n_copies`,
  `length`, `bend_radius`). These aren't filaments: a `[[filaments]]` entry
  with a tubulin dimer gives a single protofilament, not a full tube.
- **Gold fiducial beads**: `[[beads]]` entries (`radius`, `n_copies`), one per
  population; `radius` takes a single number or a `[low, high]` pair drawn per
  bead. The top-level `bead_roughness` (default `0.12`) sets how irregular each
  bead's boundary is, as an RMS fraction of its radius; it also takes a single
  number or a `[low, high]` pair drawn per bead, and `0.0` gives clean spheres. Beads avoid the membrane shell and already-placed
  filaments/microtubules, but aren't
  region-gated to cytosol/lumen. All beads go into one `gold-bead` pick
  file regardless of size.
- **Carbon support film**: at most one `[[carbon_film]]` table
  (`hole_radius`/`edge_fraction`/`edge_side`/etc.), painted into the volume
  before anything else.

Everything else (picks/segmentation toggles, compute/scaling knobs, output
naming) lives under its own panel in the
[command reference](../api/cli/build.md#specter-build-tomogram).

## Building for a tilt series

A tilted view passes through more of the specimen than the untilted one. For
a field of view of width $W$ and a slab of thickness $t$ tilted by $\theta$,
the beam crosses a width

$$
W_\theta = \frac{W + t\,\sin\theta}{\cos\theta}
$$

across the tilt axis, and only $W$ along it. A volume that is exactly the
field of view does not hold the extra material, and `specter simulate
tiltseries` fills it by mirroring the volume at its edges. The mirrored
flanks repeat whatever lies near the edge, which is most visible for a
carbon film: its edge appears a second time at high tilt.

`max_tilt_angle` builds the flanks instead. With it set, `target_shape` is
the field of view and the saved volume is wider around it:

| Axis | Volume size |
| --- | --- |
| Across `tilt_axis` | $W_\theta$ at `max_tilt_angle`, plus 8 voxels per side |
| Along `tilt_axis` | $W$ plus 40 voxels per side, the margin the tilt series propagates in |
| Z | unchanged |

```bash
specter build tomogram --config configs/tomogram.toml --max_tilt_angle 60 --tilt_axis y
```

A 300 × 1200 × 1200 field at 60° about `y` becomes a 300 × 1280 × 2936
volume. The field of view is the centred crop of that volume, and its size
is recorded in the MRC header, so `specter simulate tiltseries` images it at
`target_shape` without `--micrograph_size` being given. `tilt_axis` must be
the axis the series tilts about; a series chained through
`--tomogram_config` sets it from its own `tilt_axis`.

The following hold for a widened volume:

- Each `n_copies` (targets, membranes, filaments, microtubules, beads) is
  multiplied by the ratio of the volume's area to the field's, so the number
  per unit area is the one the configuration describes. The filler is an
  occupancy fraction and is unaffected.
- The carbon film's `edge_fraction` is a fraction of the field of view, and
  the film continues through the flank to the edge of the volume.
- Picks and label volumes cover the whole volume, flanks included.
- Build time and memory grow with the volume, a factor of 2.6 in the example
  above.

`max_tilt_angle` is unset by default, and the volume is then exactly
`target_shape`.

## Placement order & regions

Every run places components in this order: carbon film → membranes →
filaments → gold fiducial beads → protein fill. Each stage avoids what
came before it, except the carbon film: its placement isn't carbon-aware
(see `TomogramSpecimenGenerator`'s own docstring). Within the
protein-fill stage, species land in two priority tiers, independently
per region:

1. **`[[targets]]`**: placed first, each at an exact `n_copies` instance
   count. This is the annotated ground truth, always exported to picks.
2. **`[[filler]]`** (plus `filler_from_pei2016`/`filler_from_cryoetsim`):
   placed second, packed around the already-placed targets until it
   reaches `filler_occupancy_fraction` (a fraction of real footprint
   volume, per region) or the packing jams, whichever comes first, so you rarely need
   to hand-tune it. Filler is exported to picks by default, alongside the
   targets. A species declared both as a target and as filler, in the same
   location, writes its filler instances to a separate `-filler`-suffixed
   pick file, so the target file holds only the exact-count instances.
   `write_picks = false` turns off pick export entirely.

`location = "cytosol"` (default) or `"lumen"` on a `targets`/`filler` entry
only matters when a `[[membrane]]` is present. Without one, the whole box
is "cytosol." `filler_from_pei2016`/`filler_from_cryoetsim` pull from
bundled reference tables (Pei et al. 2016 generic crowding, and the
CryoETSim dataset table of Stojanovska et al. 2025 respectively; see
[Regions & protein packing](../concepts/cryoet-specimen/packing.md#filler-reference-tables)
for both) instead of hand-listing PDB codes; both are additive
and can be combined with each other and with hand-written `[[filler]]`
entries.

A `"lumen"` entry is packed inside the membranes: a vesicle's lumen, a
mitochondrion's matrix and intermembrane space, the inside of a tubule or a
cistern. An organelle cut open by a face of the box keeps the part of its
interior that lies inside the box, so the lumen's volume follows the
membranes that were placed. A run with no `[[membrane]]` table, or whose
membranes are all dropped at placement, has no lumen, and every species
declared for it is dropped with a warning naming the region's free voxel
count.

## Scattering factors & hydrogens

Two fields choose the atomic scattering factors, split by material:

- **`scattering_factors`** (default `shtyrov`) applies to biomolecules:
  targets, filler, filaments, microtubules and transmembrane proteins.
  Shtyrov factors are fitted per bonded species (Shtyrov et al. 2026), so
  they need each structure's bond topology. A `[[membrane]]` table that names its own
  `parameterization` overrides this field for that population.
- **`bulk_scattering_factors`** (default `kirkland`; Kirkland 2010) applies
  to the carbon film and the gold fiducial beads. Shtyrov factors are fitted for
  biomolecules over a limited spatial-frequency range, and bulk materials
  lie outside that domain.

Under `shtyrov`, many bonded species name a hydrogen neighbour, so atom
typing depends on hydrogens being present. A hydrogen-free deposition types
completely only when a Monomer Library is available, through
`monomer_library_path` or the `$CLIBD_MON` environment variable; without one,
roughly 44% of a hydrogen-free protein falls back to per-element Peng
factors (Peng et al. 1996). `readd_hydrogens` controls what the library does: `"auto"`
(default) keeps hydrogens a file already carries and adds them only to a
structure that has none, `true` always re-adds them from ideal geometry, and
`false` adds no hydrogen density while still using the library for typing.
See [Installation](../installation.md#monomer-library-for-shtyrov-scattering-factors)
for obtaining the library.

## Compute & scaling flags

Rendering dozens of species and packing hundreds of filler instances can
be slow or run out of memory past a small smoke-test box, so
`configs/tomogram.toml` already sets `render_workers = "auto"`,
`accumulator_device = "auto"`, and `render_chunk_size = 64`. Keep those
`"auto"` defaults for most runs rather than hand-tuning them:

- **`device`**: `cpu | cuda | cuda:0 | 0,1,2`. A comma-separated
  list of GPU indices pools those GPUs for
  concurrent per-species rendering instead of a single device; the first
  entry becomes the primary device for everything else (packing itself
  always runs on CPU regardless).
- **`render_workers`**: how many PDB species render/fetch concurrently.
  `"auto"` picks `min(n_species, 8)`, the measured sweet spot from a
  production-scale sweep. The sweep found device choice barely
  matters at this worker count.
- **`accumulator_device`**: device for the shared canvas tensors,
  decoupled from `device` (which stays the compute device regardless).
  `"auto"` estimates the canvas' memory footprint and falls back to CPU
  RAM if it wouldn't fit half of `device`'s free VRAM, useful once a
  large field of view at fine `voxel_size` needs tens of GB.
- **`render_chunk_size`**: instances rotated per GPU batch for a single species.
  Only matters once a filler species' instance count reaches the hundreds
  (a single unchunked batch can reach 8+ GB); leave unset for
  small runs.

The CLI releases each membrane's dense geometry field after generating its
density and transmembrane proteins. Python callers can retain those fields
for inspection: `TomogramSpecimenGenerator` defaults to
`retain_membrane_fields=True`. The [full shipped-config comparison](../assets/tomogram-memory/report.md)
includes GPU memory measurements, output checks and Fourier figures.

## Benchmarks: resolution vs. time and memory

To see how `voxel_size` trades off against runtime and memory, this
benchmark builds a specimen at `configs/tomogram.toml`'s own
**production-scale field of view** (1500 × 6000 × 6000 Å) at three voxel
sizes, so only the voxel grid resolution changes between runs, not the
physical amount of specimen content. The specimen itself: one
vesicle membrane, target species `1bxn` × 20, and
`filler_from_pei2016` (20 species sharing a 0.5 occupancy-fraction budget,
same filler approach as the canonical config). A single hand-picked
filler species came first, then got rejected: at this box size it
packed ~109,000 instances of that one small species to hit occupancy,
unrepresentative of real configs and, at voxel_size=2, dominated by
per-instance rendering cost:

![Same field of view rendered at voxel_size = 10, 5, and 2 Å/voxel: a sum Z projection of each output volume, showing the same membrane and densely crowded protein layout at increasing voxel resolution.](../assets/images/tomogram-benchmark-projections.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Same field of view rendered at voxel_size = 10, 5, and 2 Å/voxel: a sum Z projection of each output volume, showing the same membrane and densely crowded protein layout at increasing voxel resolution.
///

| `voxel_size` (Å/voxel) | Shape (Z, Y, X voxels) | Wall time | GPU peak | RAM peak |
|---|---|---|---|---|
| 10 | 150 × 600 × 600 | 14 s | 1.89 GB | 4.12 GB |
| 5  | 300 × 1200 × 1200 | 22 s | 5.76 GB | 4.10 GB |
| 2  | 750 × 3000 × 3000 (~6.75B voxels) | 199 s (3m 19s) | 5.37 GB | 89.66 GB |

At 10 Å and 5 Å a run is dominated by per-run species packing and the
membrane phase rather than by the canvas. The step change at 2 Å is
unambiguous: wall time is 9× the 5 Å figure, and RAM jumps to **90 GB**.
That RAM spike is `accumulator_device="auto"` doing exactly what [Compute &
scaling flags](#compute-scaling-flags) above says it does: at ~6.75
billion voxels the density volume alone is ~27 GB, comfortably past half
of this GPU's free VRAM, so the shared canvas tensors get pushed to system
RAM instead of failing with a CUDA OOM. That's also why **GPU peak falls**
from 5 Å to 2 Å, from 5.76 GB to 5.37 GB, despite a 15× bigger canvas: the
single biggest consumer (the canvas) has moved off the GPU entirely,
leaving only per-instance rendering buffers and the membrane geometry
behind.

Where the 2 Å run's time goes is worth knowing before optimizing against
it. The membrane phase is 8 s, and the cytosol species phase, which packs
and renders 21,741 instances, is 1m 56s: the 20 targets pack in under a
second, the filler packs in 9 s and renders in 1m 8s. Writing the finished
27 GB volume is most of the remaining ~1m. All 21 structures load in **0 s**, because the parsed
structures are already cached on disk; a cold cache adds the download and a
one-time parse (see [Structure cache](cache.md)).

That balance is recent. Handing a volume to `mrcfile.set_data` makes it
fill the MRC header's `rms` field with a `numpy` variance over every
voxel, which allocates a full-size temporary to do it -- profiled at 262 s
and half the run's wall clock, against ~31 s for writing the bytes.
Accumulating the header statistics slab-wise instead removed both the pass
and the temporary. Interleaved back-to-back runs put the difference at
1063 s against 345 s, and the timing became repeatable in the process: the
two runs without the whole-volume variance agree to 2 s, while the two
with it differ by 188 s, since the cost of a 27 GB temporary depends on
what else is resident at the time.

The RAM peak is set by the volume-sized arrays the build holds at once. At
2 Å each float32 or int32 array is 27 GB and each boolean mask 6.75 GB.
Three canvases are unavoidable (the density, the protein instance labels and
the membrane shell labels), and the build keeps the shell/lumen/cytosol
partition, stored as one uint8 code per voxel, plus, when there is a carbon
film, the film's footprint as a boolean mask. The membrane shell labels are
built last, after the protein stages, so the peak is these arrays together:
88 GB for this run, which has no film, and 95 GB with one. Before these were
arranged this way the same run peaked at 143 GB: boolean
masks were pooled onto the packing grid through a whole-volume float32 copy,
the partition was three separate masks, and the MRC data were written
through a memory map whose pages counted as resident memory of the process.
Take the exact numbers with a grain
of salt (one run on one machine, not a statistically averaged sweep), but
the *shape* (flat at coarse resolution, a sharp RAM/time step once the
canvas stops fitting in VRAM) is the useful, likely-to-generalize part.

Colliding real molecular footprints is cheap at this scale. At 5 Å the
packer places 18,724 filler instances to 35.9% occupancy in 6 s, and
rendering them takes 3 s, of a 22 s run. Rendering is dominated by
per-species template construction and barely moves with instance count.

That is not the obvious outcome, because at realistic density RSA rejects
~99.8% of attempts, and a rejection that tests a candidate's entire
footprint against the grid makes the reject path the whole cost. The
packer instead rejects on a sparse sample of footprint voxels first, which
is exact rather than approximate: a sampled voxel is a footprint voxel, so
finding it occupied is a genuine clash. Only a candidate that survives the
sample pays for the full comparison.

At 2 Å the collision grid would reach ~6.75 billion voxels, past the budget
`packing_voxel_size` enforces, so packing runs on a 4 Å grid while
rendering stays at 2 Å. This is automatic and needs no configuration. It
costs some packing density, since a coarser grid represents each molecule
slightly more crudely, and it is what allows a fine `voxel_size` to remain
tractable at all: colliding natively at 1 Å over this field of view would
require a 36 GB occupancy grid.

The membrane's geometry does not grow with the voxel grid. Its signed
distance is held on a 10 Å grid at every `voxel_size`, and the bilayer is
rendered only in the blocks of the volume a membrane crosses (see
[Geometry](../concepts/membrane-shape/geometry.md#narrow-band-rendering)).

**Hardware**: single NVIDIA L40 (46 GB VRAM, one idle card selected via
`SPECTER_BENCHMARK_DEVICE` (`cuda:0` for this run), with the host otherwise
close to idle (load average 4 of 128 threads at the start of the sweep), `accumulator_device="auto"`,
`render_workers="auto"`, `render_chunk_size=64`), with CuPy 14.1 (a core
dependency, see [Installation](../installation.md)), on a host with an AMD EPYC 7763 64-Core Processor (128
threads) and 503 GB system RAM. Wall time is the `run_build_tomogram()`
call only (a one-time CUDA context init immediately before it is excluded,
since it's a constant ~1-2s regardless of resolution); GPU peak is
`torch.cuda.max_memory_allocated()` **plus** what CuPy's own pool holds when
the run ends (the membrane distance transform allocates outside torch's
allocator; the pool held nothing at the end of these runs, so the transform's
transient memory on the 10 Å membrane grid is not in the figure); RAM peak is `/usr/bin/time -v`'s
"Maximum resident set size" for the whole process, each resolution run in
its own fresh subprocess so peaks don't carry over between runs. These
benchmark runs turn off picks and segmentation output (at voxel_size=2,
those label volumes alone would add ~40 GB of writes on top of
the ~27 GB density volume; real runs at this scale should budget disk
space accordingly). Reproduce with
[`docs-figures/build_tomogram_benchmark.py`](https://github.com/joelyeois/specter/blob/main/docs-figures/build_tomogram_benchmark.py)
(writes its scratch output outside the repo; the 2 Å volume alone is
larger than many systems' per-user home-directory quota).

## Output: picks & segmentation

Alongside `{filename}.mrc`, by default you get:

- **Picks** (`write_picks`): one copick-style
  `{species}-{annotation_version}_orientedpoint.ndjson` file per species,
  filler included (see [Placement order & regions](#placement-order-regions)).
  Each pick's `xyz_rotation_matrix` is the rotation the template was given,
  in xyz: the template's coordinates turned by it about the template's
  centre reproduce the copy at that location. A transmembrane protein's
  matrix maps the template's membrane axis (+z) onto the outward membrane
  normal.
- **Segmentation** (`write_segmentation`):
  `{filename}_protein_labels.mrc` (always), plus
  `{filename}_membrane_labels.mrc` and `{filename}_regions.mrc`
  (`0=cytosol`/`1=shell`/`2=lumen`/`3=carbon film`) when a `[[membrane]]`
  is set. This is the intended ground truth for membrane geometry: a
  membrane surface has no single natural "position" the way a protein
  does, so it isn't represented in the picks files.

The run in [Basic usage](#basic-usage) wrote these files, with picks for
every species:

```{ .text .output }
--8<-- "docs-includes/cli-guides/build_tomogram-files.txt"
--8<-- "docs-includes/cli-guides/build_tomogram-labels.txt"
```

![The three segmentation volumes on one slice.](../assets/images/cli-guides/build_tomogram-labels.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The three label volumes on the slice shown above: 1859 protein instances,
each in its own colour; the two membranes this slice cuts; and the region
classes. The membranes' interiors are lumen, 1.00% of the volume, including
the organelles that the box's faces cut open. The carbon film, class 3,
does not reach this slice.
///

`protein_labels` holds every protein instance on one id counter,
transmembrane proteins included; `membrane_labels` holds the bilayer they
are embedded in. The two partition the membrane rather than double-claiming
it: a voxel where a transmembrane protein displaced the lipid carries that
protein's id and is absent from the bilayer label, using the same
displacement boundary the density model itself applies (see
`MembraneGenerator.transmembrane_occupancy_fraction`). Nothing is claimed by
both, so a per-class target can be built by union and a single-label atlas
by whatever priority you prefer. Neither reduction is written for you: the
volumes are kept separate because an exclusive atlas cannot be turned back
into overlapping masks, while the reverse is trivial.

## Job tracking

By default a run writes into `output_dir` as a flat directory. Setting
`--project` or `--job_id` routes the output through `specter.jobs` instead:
the run lands in `output_dir/[project/]tomograms/J00N/`, numbered, with a
`job.json` recording the full parameter set and git commit. When this
config is chained into `specter simulate tiltseries` via
`--tomogram_config`, leaving both fields unset here while tracking the tilt
series run passes that run's project down to the tomogram. See
[Manage jobs](jobs.md) for the directory layout and the `specter jobs`
commands.

## Multiple tomograms

`--n_tomograms` generates several independent tomograms in one run. Beyond
the first, each lands in its own numbered subdirectory of
`output_dir` (`0001/`, `0002/`, ...) and, if you set `seed`/`--seed`, gets
its own incrementing seed, so runs don't collide but stay reproducible.

## Using it from Python instead of the CLI

`run_build_tomogram(config)` (`specter.pipelines`) is the same function the
CLI calls. Build a `TomogramConfig` directly in Python (or load one with
`specter.config.load_config`) instead of going through the command line.

## See also

- [`configs/tomogram.toml`](https://github.com/joelyeois/specter/tree/main/configs):
  the canonical, heavily-commented example config.
- [Cryo-ET specimen assembly](../concepts/cryoet-specimen/index.md): what
  each component is and how the pieces are composited, with a page per
  component ([membranes](../concepts/cryoet-specimen/bilayer.md),
  [filaments](../concepts/cryoet-specimen/filaments.md),
  [beads](../concepts/cryoet-specimen/beads.md),
  [carbon film](../concepts/cryoet-specimen/carbon-film.md),
  [regions & packing](../concepts/cryoet-specimen/packing.md)).
- [Membrane shape](../concepts/membrane-shape/index.md): how a membrane
  is built as the boundary of a solid, and the settings of each organelle
  kind.
- [Generate a tilt series](tilt-series.md): imaging the volume this page
  builds.
- [Configure a run](configuration.md): general TOML/CLI field reference
  conventions shared across all `specter` commands.

## References

- Ermel, U. H., Schwartz, J., Zhao, Z., Ji, D., Peck, A., Yu, Y.,
  Paraan, M., Carragher, B., Frangakis, A. S., & Harrington, K. I. S.
  (2026). copick: An open dataset interface and toolkit for collaborative
  annotation and analysis of cryo-electron tomography data. *Protein
  Science*, 35(5), e70578.
  [doi:10.1002/pro.70578](https://doi.org/10.1002/pro.70578)
- Kirkland, E. J. (2010). *Advanced computing in electron microscopy*
  (2nd ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
- Pei, L., Xu, M., Frazier, Z., & Alber, F. (2016). Simulating cryo
  electron tomograms of crowded cell cytoplasm for assessment of automated
  particle picking. *BMC Bioinformatics*, 17(1), 405.
  [doi:10.1186/s12859-016-1283-3](https://doi.org/10.1186/s12859-016-1283-3)
- Peng, L.-M., Ren, G., Dudarev, S. L., & Whelan, M. J. (1996). Robust
  parameterization of elastic and absorptive electron atomic scattering
  factors. *Acta Crystallographica Section A*, 52(2), 257–276.
  [doi:10.1107/S0108767395014371](https://doi.org/10.1107/S0108767395014371)
- Shtyrov, A., Wilson, H., Slowik, D., Yamashita, K., Li, J., Wojdyr, M.,
  et al. (2026). Measurement of atomic scattering factors by cryoelectron
  microscopy. *Proceedings of the National Academy of Sciences*, 123(19),
  e2528758123.
  [doi:10.1073/pnas.2528758123](https://doi.org/10.1073/pnas.2528758123)
- Stojanovska, F., Sanchez, R. M., Jensen, R. K., Mahamid, J., Kreshuk, A.,
  & Zaugg, J. B. (2025). CryoSiam: self-supervised representation learning
  for automated analysis of cryo-electron tomograms. *bioRxiv*.
  [doi:10.1101/2025.11.11.687379](https://doi.org/10.1101/2025.11.11.687379)
