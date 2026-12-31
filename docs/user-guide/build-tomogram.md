# Build a tomogram specimen

`specter build tomogram` builds a cryo-ET specimen volume from any
combination of membranes, filaments (for example F-actin), microtubules,
gold fiducial beads, a carbon support film, and densely packed protein
species, which are confined to cytosol or lumen when a membrane is present.
It writes a `.mrc` potential volume, copick-style (Ermel et al. 2026)
`.ndjson` ground-truth picks and, by default, segmentation label volumes.
The `.mrc` is the `--volume_path` of
[`specter simulate tiltseries`](tilt-series.md), which images it.

## Basic usage

The specimen is described by a TOML config. The example config is in the
repository under
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs) and is
not installed with the package:

```bash
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/tomogram.toml
specter build tomogram --config tomogram.toml
```

The command writes `tomograms/tomogram.mrc`, three label volumes and one pick
file per species under the working directory. Any flag overrides the
corresponding field of the config, for example `--voxel_size 10` for a
faster, coarser build.

**Requirements.** The shipped config describes a 1500 × 6000 × 6000 Å volume
at 5 Å/voxel with membranes, filaments, microtubules, a carbon film, six
target species and a protein filler. It builds in about one minute on one GPU
and writes 4.3 GB. A CUDA GPU is
recommended; the default `device = "cuda"` falls back to the CPU with a
warning. The first run fetches 26 structures from the PDB. The default
`shtyrov` scattering factors need a Monomer Library for complete atom typing;
see [Scattering factors & hydrogens](#scattering-factors-hydrogens).

The run below, from a checkout of the repository with a fixed seed, built the
volume shown:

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

## Common options

`configs/tomogram.toml` is the file to copy and edit. It sets every component
except the gold beads and the F-actin preset, which are present as commented
entries.

- **Box size**: `target_shape` (Z, Y, X voxels) and `voxel_size` (Å/voxel).
  `max_tilt_angle` widens the volume around that box for a tilt series; see
  [Building for a tilt series](#building-for-a-tilt-series).
- **Protein species**: the `[targets]` table lists species placed at an exact
  `n_copies` each, and the `[filler]` table, `filler_from_pei2016` and
  `filler_from_cryoetsim` give the species packed around them up to
  `filler_occupancy_fraction`. See
  [Placement order & regions](#placement-order-regions).
- **Membranes**: `[[membrane]]` entries, each with a `kind` (`"vesicle"`,
  `"tubules"`, `"cisterna"` or `"mitochondrion"`), the settings of that kind
  (`radius`, `length`, `lumen_width` and so on, each a number or a
  `[low, high]` range drawn per copy, with defaults sized to the box), and
  `n_copies` for several independently drawn copies.
  [Organelle kinds](../concepts/membrane-shape/organelles.md) lists every
  setting. `[[membrane_transmembrane_specs]]` entries embed proteins in the
  bilayers.
- **Filaments**: `actin` (the built-in F-actin preset) or `[[filaments]]`
  entries for other single-strand species.
- **Microtubules**: `[[microtubules]]` entries are 13-protofilament tubes
  with a lumen and an A-lattice seam (`n_protofilaments`, `n_copies`,
  `length`, `bend_radius`). A `[[filaments]]` entry with a tubulin dimer
  gives a single protofilament, not a tube.
- **Gold fiducial beads**: `[[beads]]` entries (`radius`, `n_copies`), one
  per population. `radius` is a number or a `[low, high]` pair drawn per
  bead. `bead_roughness` (default `0.12`) is the RMS irregularity of each
  bead's boundary as a fraction of its radius, also a number or a pair, and
  `0.0` gives spheres. Beads avoid the membrane shell and the filaments and
  microtubules already placed, and are not confined to cytosol or lumen. All
  beads are written to one `gold-bead` pick file.
- **Carbon support film**: at most one `[[carbon_film]]` table
  (`hole_radius`, `edge_fraction`, `edge_side` and so on), placed before
  every other component.
- **Reproducibility**: `seed` fixes placement, orientations and membrane
  shapes. An unset seed is drawn and printed.

The [command reference](../api/cli/build.md#specter-build-tomogram) documents
every field, including the pick and segmentation toggles, the compute
settings and output naming.

## Output: picks & segmentation

Beside `{filename}.mrc`, the command writes by default:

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
  is set. The label volumes are the ground truth for membrane geometry: a
  membrane surface has no single position, so it is not represented in the
  pick files.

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
`MembraneGenerator.transmembrane_occupancy_fraction`). No voxel is claimed
by both, so a per-class target is their union and a single-label atlas
follows from any priority order. The volumes are written separately because
an exclusive atlas cannot be converted back into overlapping masks.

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
- Build time and memory grow with the volume, by a factor of 2.6 in the
  example above.

`max_tilt_angle` is unset by default, and the volume is then exactly
`target_shape`.

The bend of a specimen under the beam is applied when the volume is imaged,
over the flanks as well as the field; see
[Bending the specimen](tilt-series.md#bending-the-specimen).

## Placement order & regions

Every run places components in this order: carbon film → membranes →
filaments and microtubules → gold fiducial beads → protein fill. Each stage
avoids what was placed before it; see
[Cryo-ET specimen assembly](../concepts/cryoet-specimen/index.md) for the
obstacles each stage respects. Within the protein fill, species are placed in
two tiers, independently per region. Each species is an inline table in the
`targets` or `filler` list of its table, as in the shipped config:

```toml
[targets]
targets = [
    { pdb_source = "7VD8", n_copies = 15 },
    { pdb_source = "6QZP", n_copies = 15 },
]

[filler]
filler = [
    { pdb_source = "1fa2", location = "lumen" },
]
filler_from_pei2016 = true
```


1. **Targets** (`[targets]`): placed first, each at an exact `n_copies`. They
   are the annotated ground truth and are always exported to picks.
2. **Filler** (`[filler]`, with `filler_from_pei2016` and
   `filler_from_cryoetsim`): placed second, packed around the targets until
   it reaches `filler_occupancy_fraction` (a fraction of footprint volume,
   per region) or nothing more fits, whichever comes first. Filler is exported
   to picks by default. A species declared both as a target and as filler, in the same
   location, writes its filler instances to a separate `-filler`-suffixed
   pick file, so the target file holds only the exact-count instances.
   `write_picks = false` turns off pick export entirely.

Two settings make a specimen less crowded. `filler_occupancy_fraction` places
fewer molecules at random positions, as in a dilute sample, and takes effect
below about 0.4, where the packer jams. `packing_gap` keeps every protein at
least that many ångström from its neighbours and still fills the volume, which
spaces the molecules evenly. A gap of 10 Å packs about 20% less densely than
contact, and 20 Å about 35% less.

`location = "cytosol"` (default) or `"lumen"` on a target or filler entry
has an effect only when a `[[membrane]]` is present; without one the whole
box is cytosol. `filler_from_pei2016` and `filler_from_cryoetsim` take their
species from bundled reference tables (the generic crowding set of Pei et al.
2016, and the CryoETSim dataset table of Stojanovska et al. 2025; see
[Regions & protein packing](../concepts/cryoet-specimen/packing.md#filler-reference-tables)).
Both are additive and combine with each other and with hand-written filler
entries. `filler_table_min_mw_kda` and `filler_table_max_mw_kda` restrict the
tables by molecular mass, and `filler_pei2016_abundance_weighting` weights
the Pei et al. species by their published abundance. `filler_table_exclude`
leaves out species by PDB code. The CryoETSim table holds 15 ribosomes and
ribosomal subunits, which beside a ribosome target are unlabelled copies of
it and should be excluded.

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

## Multiple tomograms

`--n_tomograms N` builds several independent tomograms in one run. With
`N > 1`, every tomogram, the first included, is written to its own numbered
subdirectory of `output_dir` (`0001/`, `0002/`, and so on). Each takes its
own seed derived from the run's `seed` and its index, so the tomograms differ
and a seeded run is repeatable. When `seed` is unset, one is drawn for the
run and printed.

## Job tracking

By default a run writes into `output_dir` as a flat directory. `--project` or
`--job_id` routes the output through `specter.jobs`: the run is written to
`output_dir/[project/]tomograms/J00N/`, numbered, with a `job.json` that
records the full parameter set and the git commit. When this config is
chained into `specter simulate tiltseries` through `--tomogram_config`,
leaving both fields unset here while tracking the tilt-series run passes that
run's project to the tomogram. See [Manage jobs](jobs.md) for the directory
layout and the `specter jobs` commands.

## Compute and memory { #benchmarks-resolution-vs-time-and-memory }

`voxel_size` sets the cost of a build. At the field of view of the shipped
config (1500 × 6000 × 6000 Å), with one membrane and a 20-species filler:

| `voxel_size` (Å/voxel) | Shape (Z, Y, X voxels) | Wall time | GPU peak | RAM peak |
|---|---|---|---|---|
| 10 | 150 × 600 × 600 | 14 s | 1.89 GB | 4.12 GB |
| 5  | 300 × 1200 × 1200 | 22 s | 5.76 GB | 4.10 GB |
| 2  | 750 × 3000 × 3000 | 199 s | 5.37 GB | 89.66 GB |

Time and memory change little between 10 Å and 5 Å. At 2 Å the canvas no
longer fits on the device and is held in host memory, which reaches 90 GB,
and the three label volumes add about 40 GB of output to the 27 GB volume.

`device` takes `cpu`, `cuda`, `cuda:0`, or a comma-separated list of GPU
indices, which pools those devices for per-species rendering. The shipped
config sets `render_workers = "auto"`, `accumulator_device = "auto"` and
`render_chunk_size = 64`, which suit most runs.
[Performance and memory](performance.md#tomogram-specimens) describes each
setting, where the time and memory of the 2 Å build go, and how the
measurements were made.

## Using it from Python

`run_build_tomogram(config)` (`specter.pipelines`) is the function the
command calls. It takes a `TomogramConfig`, built directly or loaded with
`specter.config.load_config`.
[Cellular specimens for cryo-ET](../tutorials/cellular-specimens.md) builds a
specimen with the `specter.specimen` objects.

## See also

- [`configs/tomogram.toml`](https://github.com/joelyeois/specter/tree/main/configs):
  the commented example config.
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
- [Performance and memory](performance.md#tomogram-specimens): timing,
  memory and the compute settings.
- [Configure a run](configuration.md): how configs and flags combine.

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
