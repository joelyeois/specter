# Regions & protein packing

![A region-gated run: density on the left, ground-truth labels on the right, showing a cytosol species outside every vesicle and a lumen species only inside them.](../../assets/images/cryoet-packing-hero.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
A region-gated run: density on the left, ground-truth labels on the right, showing a cytosol species outside every vesicle and a lumen species only inside them.
///

Protein fill is the last and densest stage of specimen assembly. It has
two parts. The volume is first classified into cytosol, lumen and shell,
which determines where each species may be placed. Each region is then
filled by Random Sequential Addition (RSA; Widom 1966) carried to
saturation, which collides each molecule's rotated footprint against a running occupancy grid that already
holds the obstacles and the region boundary.

!!! example "In code"
    This page is the theory behind [Cellular specimens for cryo-ET](../../tutorials/cellular-specimens.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.specimen.tomogram._regions`, `specter.specimen.packing`,
    `specter.specimen`.
    `docs-figures/cryoet_specimen_packing.py` produces the figures.

## Regions from each membrane's solid

Every membrane is the boundary of a solid, a field `phi` that is negative
inside it (see [Membrane geometry](../membrane-shape/geometry.md)). That
solid is the organelle's interior: a vesicle's lumen, the matrix and
intermembrane space of a mitochondrion, the inside of a tubule or a
cistern. Each instance's generator evaluates its outermost solid on its own
output grid, the generator composites those interiors into one mask, and
the classifier reads the regions off it:

```
shell   = density > threshold                    (bilayer material, and carbon film)
lumen   = inside any membrane's solid, and not shell
cytosol = everything else
```

The three masks partition the volume: every voxel belongs to exactly one.
The signed distance is interpolated trilinearly from its 10 Å grid; the
interpolation error is a fraction of an ångström for a surface with the
regularised reach, far inside the band the shell already claims, so the
choice of side is exact wherever it matters.

An organelle cut by a face of the box keeps its lumen. A connected-component
reading of the shell's complement, which the classifier still provides for
a density with no membranes behind it, cannot do this: the cut opens the
interior to the face, and the interior then counts as reachable from
outside. The same reading calls any pocket sealed off by shell lumen, such
as the space between two touching membranes or under the carbon film,
where the solid-based classification correctly leaves it in the cytosol.

The carbon film is classified as `shell` by the same density threshold.
For this stage, shell is dense material into which nothing may be packed,
and the film meets that definition.

The classification runs once, on the composited volume, after the
generator merges every membrane instance.

## Two priority tiers

Within each region, the packer places species in two passes:

1. **Targets**: `n_copies` on a spec. An exact instance count, placed
   first into a still-mostly-empty region. This is the annotated ground
   truth, and it lands in picks by default.
2. **Filler**: `ratio` on a spec. The packer fills in around the
   already-placed targets, drawing species in proportion to their ratios,
   until it reaches the occupancy budget or the packing jams. Filler is
   also exported to picks by default, into a separate `-filler`-suffixed
   file when the same species is also a target in that region.

Targets are placed first because an exact count can be met only while the
region is still mostly empty; a region already jammed with filler would
accept few of them. Ratios compare species within one region only: the
packer fills the cytosol and the lumen independently, so a cytosol ratio
and a lumen ratio have no relationship.

When the volume is built wider than its field of view for a tilt series
(`max_tilt_angle`; see [Overview](index.md#assembly-order)), every
`n_copies` is scaled by the added area, so the number density of targets
in the field of view is unchanged.

## What the packer collides

The body the packer collides is the molecule's own shape. It rasterizes each
species into a binary footprint, rotates it, and accepts a position only if
no voxel of the rotated molecule meets a voxel already taken. The collision
body is therefore the molecule, resolved to the packing voxel size. Species
are placed in order of decreasing footprint size, each in 256 random
orientations (`n_orientations`). By default no clearance is added between
instances: molecules in crowded cytoplasm are in contact, so two footprints
may occupy adjacent voxels.

### Packing to saturation

RSA draws a random position and orientation and keeps the copy if it fits.
Near its ceiling almost every draw fails, so a packer that stops after a run
of failures leaves many places unfilled. The packer
(`pack_saturated_3d`) therefore works in two steps:

1. **Draw.** Positions and orientations are drawn at random and tested
   together, until a batch of two million draws adds less than 1% to the
   species' copies.
2. **Search.** Each of 64 orientations is tested at every voxel of the
   volume, and copies are placed at random among the positions that are free.

The occupancy is stored as bits, 64 voxels to a word. Shifting it by a
footprint voxel and combining the shifted copies with OR leaves a zero bit
wherever none of those voxels is occupied, so one orientation is tested at
all 432 million voxels of a 300 × 1200 × 1200 volume in about 20 ms. The
positions that pass are tested on the complete footprint. A volume only fills
up, so an orientation that fits nowhere never fits again, and one pass over
the orientations ends with a volume into which no further copy fits in any of
them. No trial budget is involved.

| 750 × 2000 × 2000 Å, 5 Å voxels | draws, stopping after 5000 failures | to saturation |
|---|---|---|
| 20 species of Pei et al. (2016), volume fraction | 0.221 | **0.274** |
| as concentration | 304 mg/mL | **376 mg/mL** |
| 161 species of CryoETSim, volume fraction | 0.247 | **0.283** |
| as concentration | 339 mg/mL | **389 mg/mL** |

Volume fractions are of macromolecule, at 1.21 Å³/Da, in the interior of the
box. Bacterial cytoplasm carries 300–400 mg/mL of macromolecule (Zimmerman &
Trach 1991, for *E. coli*), of which 200–320 mg/mL is protein (Elowitz et al.
1999). Cultured mammalian cytoplasm is far more dilute: HeLa cytoplasm holds
about 76 mg/mL of protein (Liu et al. 2022). A saturated pack is therefore as
crowded as bacterial cytoplasm, and other specimens need a sparser one.

### Packing less densely

Two settings lower the density, and they arrange the molecules differently.

- `occupancy_fraction` limits how many copies are placed. The copies stay at
  random positions, some of them in contact, as in a dilute solution.
- `packing_gap` keeps a clearance around every copy, from its neighbours and
  from membranes, filaments and beads. The volume is still filled until no
  copy fits, which spaces the molecules evenly.

![Fraction of the volume filled against packing_gap, falling from 0.40 at contact to 0.18 at 40 Å.](../../assets/images/cryoet-packing-gap.png){ width="560" style="display:block;margin:1.2em auto;" }
///caption
Fraction of the volume filled against packing_gap, for the 20 species of Pei et al. (2016).
///

The gap acts in steps of the voxel grid. A gap below one render voxel has no
effect, and the packer warns about it.

### Footprints against bounding spheres

The alternative is to collide one circumscribing sphere per instance, of
radius `PDB.max_diameter / 2`. Gold fiducials and membrane instances are
placed that way (see
[Sphere packing](#sphere-packing-for-beads-and-membranes)), since a bead is
a sphere and a membrane instance is placed before its bilayer is built. For
proteins the sphere is a poor approximation. Measured over 180 cached
species, a molecule's 6.8 Å envelope fills only about 0.178 of its own
bounding sphere, so an elongated or concave molecule reserves several times
the volume it occupies.

![Achieved macromolecule volume fraction against requested occupancy_fraction, for bounding-sphere and footprint collision, with the physiological crowding band and CryoTomoSim's own density marked.](../../assets/images/cryoet-packing-backends.png){ width="620" style="display:block;margin:1.2em auto;" }
///caption
Achieved macromolecule volume fraction against requested occupancy_fraction, for bounding-sphere and footprint collision, with the physiological crowding band and CryoTomoSim's own density marked.
///

The figure sweeps six species at 5 Å. Absolute values depend on the species
mix and the voxel size, so the separation between the curves is the result.
The two geometries are drawn from candidate pools sized separately:
`occupancy_fraction` is a budget in the volume of whatever is collided, and
a bounding sphere has about 5.6 times the volume of the molecule's
envelope, so one setting corresponds to different pools under the two.
Bounding spheres stop far below the density of bacterial cytoplasm at any
setting. For reference,
[CryoTomoSim](https://github.com/carsonpurnell/cryotomosim_CTS)'s
(Purnell et al. 2023) own output weighs 0.240 by the same measure, and it
also collides real shapes rather than spheres.

### Packing on a coarser grid than the render

`packing_voxel_size` runs collision on a coarser grid than the render.
The collision grid, rather than the render, drives the cost of a fine
`voxel_size`: at 1 Å over a production field of view the grid has 36 billion
voxels, each tested in every orientation.
Left unset, this engages automatically once the grid would exceed roughly
a billion voxels, so ordinary boxes stay untouched and a fine
`voxel_size` degrades to coarser collision instead of failing outright.

The packer builds footprints at the render voxel size and max-pools them
down, instead of rasterizing at the coarse size directly. A mask rasterized
coarsely marks only voxels containing an atom centre, and at 2 Å the 1.9 Å
van der Waals pad rounds to no dilation, so instances would pack about 2 Å
closer than heavy-atom contact allows. Measured against a native 1 Å pack,
pooling to 2 Å reaches volume fraction 0.264 against 0.269 with no
overlapping voxels, 8.8× faster. The same run with coarsely rasterized
masks reaches 0.348, an excess that comes from under-sized collision
geometry.

The coarse grid tiles the render canvas from its first voxel, so when the
pooling factor does not divide the canvas, the last packing voxel of an axis
also covers render voxels past the canvas's far face. On an axis that may
not be clipped (`clip_axes`), the packer also tests each footprint's extent
on the render grid and rejects one that would reach past that face, so no
copy loses density at the edge.

## Sphere packing, for beads and membranes

Gold fiducials and membrane instances are packed by bounding radius
(`pack_hard_spheres_3d`). This packer is also Random Sequential Addition,
vectorized across candidates. It places spheres in stages of decreasing
radius, one stage per unique radius, carrying accepted spheres forward.
Within a stage, every remaining candidate receives one trial position per
pass. Positions are generated and conflict-checked together through a
[`vesin`](#references) neighbour list, and candidates that conflict within
one pass are resolved by a single independent-set selection in which the
candidate of lowest random priority in each conflict is kept.

Resolving many candidates per pass runs about 90× faster than a sequential
RSA loop at a few thousand spheres and accepts about 99% as many.

A membrane instance that finds no position clear of the other instances,
the box walls and the carbon film is dropped with a warning and is not
generated.

![Left, drawn versus accepted instances per species radius. Right, acceptance rate by radius.](../../assets/images/cryoet-packing-staging.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left, drawn versus accepted instances per species radius. Right, acceptance rate by radius.
///

A large sphere has more potential conflict partners than a small one at
any given density, so a single mixed pool would under-place the large
species. Placing the largest first gives each radius the emptiest box
available to it. Acceptance still falls with radius, as the figure shows,
because the excluded volume per sphere grows with it.

### Where the ceiling is

RSA saturates well below random close packing. For identical spheres in
three dimensions the saturation density is 0.3841 (Zhang & Torquato 2013;
0.38278 in Torquato et al. 2006). `occupancy_fraction` is therefore an
upper budget on the candidate pool, and the achieved density is whatever
the geometry admits below it. Bare spheres show the ceiling in its simplest
form:

![Achieved bare-sphere occupancy against requested occupancy_fraction, for a monodisperse and a polydisperse pool.](../../assets/images/cryoet-packing-rsa-limit.png){ width="620" style="display:block;margin:1.2em auto;" }
///caption
Achieved bare-sphere occupancy against requested occupancy_fraction, for a monodisperse and a polydisperse pool.
///

Requested and achieved occupancy agree up to about 0.2 and diverge above
it. A monodisperse pool levels off near 0.29, below the saturation density
for three reasons of roughly equal size, measured at the figure's settings
(a direct `pack_hard_spheres_3d` call on a 2000 Å box with \(r = 60\) Å
and a clearance `gap` of 5 Å; the tomogram generator fixes `gap` at 0):

- **The gap.** Each sphere excludes a radius of \(r + g/2\), with \(g\)
  the `gap`, so the bare volume plotted is \((60/62.5)^3 = 0.885\) of the
  excluded volume the packer actually fills. This costs about 0.04.
- **The walls.** Spheres may not cross the box faces, which depletes a
  boundary layer. In a box about 16 diameters across this costs about 0.02
  against the box interior.
- **The trial budget.** The remaining gap to saturation shrinks only as
  \(\tau^{-1/3}\) in the number of trials \(\tau\) (the asymptotic
  approach to RSA saturation known as Feder's law; Torquato et al. 2006),
  and the default `max_passes` and `stall_patience`
  of `pack_hard_spheres_3d` stop long before saturation. Measured in excluded volume
  over the box interior, the default reaches 0.35; ten times the passes
  reaches 0.37, and a hundred times the passes with a pool three times as
  large reaches 0.377.

The polydisperse pool reaches 0.42 at a requested 1.0 and is still
rising there, because small spheres fit into gaps the large ones leave.
That value is a measurement at the default trial budget, not a known
saturation density.

Footprint packing jams too, and polydispersity raises its ceiling the same
way, measured in macromolecule volume fraction on real molecules:

![Achieved macromolecule volume fraction against requested occupancy_fraction, for a single species and a five-species mix.](../../assets/images/cryoet-packing-shape-jamming.png){ width="600" style="display:block;margin:1.2em auto;" }
///caption
Achieved macromolecule volume fraction against requested occupancy_fraction, for a single species and a five-species mix.
///

A single species saturates near 0.23, and a five-species mix near 0.35,
because a large footprint leaves gaps that smaller species fill. A high
budget therefore lets the packing run to jamming, and the density follows
from the geometry without tuning.

Raising the mass floor of a reference table (`filler_table_min_mw_kda`)
increases the achieved occupancy more than raising the budget does: very
small species consume placement attempts while adding almost no volume.

## One field for obstacles and regions

Footprint packing needs no distance field. Membranes, filaments, carbon
and placed instances are already volumes, so the packer stamps them
directly into the one boolean grid it collides against. A region is
restricted by seeding that grid as occupied everywhere outside it:

![Three panels of one z-slice: the region complement alone, then with a membrane and filament stamped in, then with every packed protein added.](../../assets/images/cryoet-packing-occupancy-grid.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Three panels of one z-slice: the region complement alone, then with a membrane and filament stamped in, then with every packed protein added.
///

The packer rejects a candidate if its rotated footprint meets any set
voxel, so obstacle avoidance, region restriction and instance-instance
collision reduce to one test. The interior of each placed microtubule is
stamped as occupied along its whole length, so nothing is packed into a
microtubule lumen.

Beads and membrane instances have no footprint to test and use a distance
field instead: a field giving the physical distance to the nearest
forbidden voxel. A candidate is rejected unless the field, sampled at its
centre, exceeds its radius, so that the whole sphere clears the forbidden
set. The walls a sphere must stay
inside are the faces of the render canvas, which on an even axis is centred
half a voxel off the origin (see
[Conventions](../conventions.md#canvas-coordinates)).

![The shell distance field, the field from already-placed spheres, and their elementwise minimum, with rejected centres shaded.](../../assets/images/cryoet-packing-exclusion-field.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The shell distance field, the field from already-placed spheres, and their elementwise minimum, with rejected centres shaded.
///

Several forbidden sets are combined by taking the union of their masks
before the distance transform, which equals the elementwise minimum of
their fields (the third panel above). Bead placement combines the membrane
shell and the placed filaments in this way. Protein fill does not use the
field; it collides against the boolean occupancy grid described above.

In the first panel the valid region includes the vesicle's interior: a
distance field does not distinguish inside from outside, which is the
purpose of the region masks.

### Sampling from the allowed region

When the allowed region is a small fraction of the box, uniform sampling
over the box rarely proposes a centre inside it, and the pass budget can
expire with nothing placed although valid positions exist. The sphere
packer therefore accepts a `sampling_mask` and draws each candidate from a
random `True` voxel of the allowed region, with sub-voxel jitter.

The tomogram generator passes one for the gold beads, with a pass budget
of `region_max_passes` (TOML `membrane_region_max_passes`, default 300),
and for membrane instances when a carbon film is present, with a fixed
budget of 2000 passes. Protein fill restricts its region through the
occupancy grid.

## Filler reference tables

Two bundled tables supply background species without listing them
individually. Both add to each other and to any `[[filler]]` entries in
the config.

![Left, PEI2016 species by mass and relative abundance. Right, the mass coverage of both bundled tables.](../../assets/images/cryoet-packing-filler-tables.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left, PEI2016 species by mass and relative abundance. Right, the mass coverage of both bundled tables.
///

- **`PEI2016_CROWDING_TABLE`**: 20 species from Pei et al. (2016),
  transcribed from that paper's supplementary Table S1, including its
  relative-abundance column (`occurrence_freq`). The species are drawn at
  equal ratios by default. `filler_pei2016_abundance_weighting = true`
  weights each by its `occurrence_freq` instead, normalised to a mean of 1
  over the selected species, so the table's combined share against other
  filler is the same in both modes. (The paper lists 21; the PDB obsoleted its
  2AWB entry in 2014, and the table drops it rather than repointing it,
  since it would only have duplicated a ribosome-class size range.)
- **`CRYOETSIM_PARTICLE_TABLE`**: 161 species in four categories
  (macromolecules, nucleosomes, transcription and translation,
  distractors), selectable by category. Transcribed from the CryoETSim
  dataset's species table (Stojanovska et al. 2025).

Both route through `build_filler_pool_specs`, which filters by mass range,
category or code and adapts either table to the flat filler spec format.

The tables are published reference sets for generic crowded cytoplasm and
do not describe a specific specimen. Composition varies by organism and
cell state, and most of it lies below the identification threshold of an
experimental dataset. A user-supplied list replaces them with no other
change.

## Parameters at a glance

| Parameter | Meaning | Default |
|---|---|---|
| `location` | `cytosol` or `lumen`, per species | `cytosol` |
| `n_copies` | Exact instance count (target mode) | — |
| `ratio` | Relative abundance among filler species in the same region | 1.0 |
| `occupancy_fraction` (TOML `filler_occupancy_fraction`) | Candidate-pool volume budget, per region, in footprint volume | 0.2 (TOML 0.5) |
| `packing_gap` | Clearance around every protein, Å | 0 |
| `n_orientations` | Orientations drawn per species | 256 |
| `packing_voxel_size` | Collide on a coarser grid than the render | auto |
| `clip_axes` | Per axis (z, y, x): whether an instance's body may extend past that wall | all `False` |
| `region_max_passes` (TOML `membrane_region_max_passes`) | Placement passes for the gold-bead packer | 300 |
| `region_density_threshold` (TOML `membrane_region_density_threshold`) | Shell threshold for classification | 5% of peak |

Names are the `TomogramSpecimenGenerator` arguments. `specter build
tomogram` reads the TOML spelling where one is given and rejects the
generator spelling as an unknown field.

## Limitations

- **Voxel-quantized collision.** Footprints are rasterized on the packing
  grid, so the packer resolves a molecule only to that voxel size.
- **No spatial structure within a region.** Placement is uniform
  throughout a region, with no clustering, gradient or surface affinity.
  The air-water-interface adsorption bias of `MicrographSpecimenGenerator`
  has no equivalent here.
- **Coarse-field bleed** (beads and membrane instances). For very large
  boxes their exclusion field is built on a coarsened grid, and trilinear
  sampling near a boundary lets a candidate's distance run a couple of Å
  past the exact value.
- **Contact without interpenetration.** Instances may touch but do not
  overlap. The surface loops and hydration shells of real proteins
  interdigitate slightly, which CryoTomoSim models with a softer overlap
  test (Purnell et al. 2023). An overlap tolerance is omitted because it
  would make instance labels ambiguous at the contacts between molecules.
- **Jammed, non-equilibrium densities.** RSA is an irreversible deposition
  process, and its densities have no thermodynamic meaning.

## References

- Pei, L., Xu, M., Frazier, Z., & Alber, F. (2016). Simulating cryo
  electron tomograms of crowded cell cytoplasm for assessment of automated
  particle picking. *BMC Bioinformatics*, 17(1), 405.
  [doi:10.1186/s12859-016-1283-3](https://doi.org/10.1186/s12859-016-1283-3)
- Elowitz, M. B., Surette, M. G., Wolf, P.-E., Stock, J. B., & Leibler, S.
  (1999). Protein mobility in the cytoplasm of *Escherichia coli*.
  *Journal of Bacteriology*, 181(1), 197–203.
  [doi:10.1128/JB.181.1.197-203.1999](https://doi.org/10.1128/JB.181.1.197-203.1999)
- Liu, X., Oh, S., & Kirschner, M. W. (2022). The uniformity and stability
  of cellular mass density in mammalian cell culture. *Frontiers in Cell
  and Developmental Biology*, 10, 1017499.
  [doi:10.3389/fcell.2022.1017499](https://doi.org/10.3389/fcell.2022.1017499)
- Purnell, C., Heebner, J., Swulius, M. T., Hylton, R., Kabonick, S.,
  Grillo, M., Grigoryev, S., Heberle, F., Waxham, M. N., & Swulius, M. T.
  (2023). Rapid synthesis of cryo-ET data for training deep learning
  models. *bioRxiv*.
  [doi:10.1101/2023.04.28.538636](https://doi.org/10.1101/2023.04.28.538636)
  ([CTS source](https://github.com/carsonpurnell/cryotomosim_CTS))
- Stojanovska, F., Sanchez, R. M., Jensen, R. K., Mahamid, J., Kreshuk, A.,
  & Zaugg, J. B. (2025). CryoSiam: self-supervised representation learning
  for automated analysis of cryo-electron tomograms. *bioRxiv*.
  [doi:10.1101/2025.11.11.687379](https://doi.org/10.1101/2025.11.11.687379)
- Torquato, S., Uche, O. U., & Stillinger, F. H. (2006). Random sequential
  addition of hard spheres in high Euclidean dimensions. *Physical Review
  E*, 74(6), 061308.
  [doi:10.1103/PhysRevE.74.061308](https://doi.org/10.1103/PhysRevE.74.061308)
- vesin. Compute neighbor lists for atomistic systems (software); the
  neighbour list behind the vectorized conflict check.
  [github.com/Luthaf/vesin](https://github.com/Luthaf/vesin)
- Widom, B. (1966). Random sequential addition of hard spheres to a volume.
  *The Journal of Chemical Physics*, 44(10), 3888–3894.
  [doi:10.1063/1.1726548](https://doi.org/10.1063/1.1726548)
- Zhang, G., & Torquato, S. (2013). Precise algorithm to generate random
  sequential addition of hard hyperspheres at saturation. *Physical Review
  E*, 88(5), 053312.
  [doi:10.1103/PhysRevE.88.053312](https://doi.org/10.1103/PhysRevE.88.053312)
- Zimmerman, S. B., & Trach, S. O. (1991). Estimation of macromolecule
  concentrations and excluded volume effects for the cytoplasm of
  *Escherichia coli*. *Journal of Molecular Biology*, 222(3), 599–620.
  [doi:10.1016/0022-2836(91)90499-V](https://doi.org/10.1016/0022-2836(91)90499-V)
