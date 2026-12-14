# Cryo-ET specimen assembly

![A simulated cryo-ET specimen, summed along Z: crowded cytosolic protein, three vesicles, actin filaments, two long flexible microtubules crossing the field of view, gold fiducial beads, and a carbon film edge along the bottom.](../../assets/images/cryoet-tomogram-hero.png){ width="700" style="display:block;margin:1.2em auto;" }
///caption
A simulated cryo-ET specimen, summed along Z: crowded cytosolic protein, three vesicles, actin filaments, two long flexible microtubules crossing the field of view, gold fiducial beads, and a carbon film edge along the bottom.
///

`TomogramSpecimenGenerator` is the single specimen generator behind
[`specter build tomogram`](../../user-guide/build-tomogram.md). It
composites a cryo-ET-scale potential volume from the seven components
below and returns it with the ground-truth labels that describe it.

Every component is optional. A run needs at least one of them; any
combination is valid.

!!! example "In code"
    This page is the theory behind [Cellular specimens for cryo-ET](../../tutorials/cellular-specimens.md) and [Tilt series](../../walkthrough/tilt-series.md), which show it step by step with code and figures.

!!! info "Source"
    `specter.specimen.tomogram`, plus the per-component modules
    linked below. `docs-figures/cryoet_specimen_overview.py` produces the
    figures: it drives the real generator once and draws every panel from
    that one run's own outputs.

## The components

| Component | What it is | Module |
|---|---|---|
| [Carbon support film](carbon-film.md) | A holey-grid film with a rough 3D rim | `specimen._carbon` |
| [Membrane shape](../membrane-shape/index.md) | Organelle geometry: vesicles, tubules, cisternae and mitochondria as boundaries of solids | `specimen.membrane._geometry`, `._primitives`, `._organelles` |
| [Bilayer & transmembrane proteins](bilayer.md) | Turning that geometry into calibrated potential, and embedding proteins in it | `specimen.membrane._profile`, `._render`, `._placement` |
| [Filaments](filaments.md) | Random-walk polymers (F-actin, single protofilaments) | `specimen.filament` |
| [Microtubules](microtubules.md) | Closed 13-protofilament tubes, lumen and A-lattice seam | `specimen.filament` |
| [Gold fiducial beads](beads.md) | Real fcc gold at real bulk density | `specimen._grid` |
| [Regions & protein packing](packing.md) | Cytosol/lumen classification from each membrane's solid, shape- and sphere-based RSA placement, crowding tables | `specimen.packing`, `specimen.tomogram._regions`, `specimen` (the crowding tables) |

Amorphous ice is not among them. A `specter build tomogram` volume is the
specimen alone, and ice is added when the volume is imaged. See [Ice structure](../ice.md) and
[Generate a tilt series](../../user-guide/tilt-series.md).

## Assembly order

Generation is strictly sequential, and each stage is only aware of the
stages before it:

```
carbon film → membranes → filaments/microtubules → gold beads → targets → filler
```

An accepted placement is never moved. A candidate position that fails is
rejected without backtracking, so each stage has less placement freedom
than the one before it.

Each stage checks a different set of obstacles, and skips the rest:

| Stage | Avoids | Doesn't avoid |
|---|---|---|
| Carbon film | — (painted first, into an empty canvas) | — |
| Membranes | Carbon, other membranes | — |
| Filaments | Carbon (monomers landing in it are dropped) | Membrane shell, other filaments |
| Microtubules | Carbon (dimers landing in it are dropped) | Membrane shell, filaments, other microtubules |
| Gold beads | Membrane shell, carbon, filaments/microtubules, other beads | Nothing (not region-gated: fiducials sit in the ice) |
| Targets | Membrane shell, carbon, filaments/microtubules, beads; restricted to their `location` region | — |
| Filler | All of the above, plus already-placed targets | — |

Two consequences are visible in a rendered volume:

- **Membranes avoid the film by bounding sphere.** The rendered shape of
  an irregular organelle can still reach it, so the generator zeroes the
  density that would fall on carbon before compositing, and the volume and
  that instance's shell label agree.
- **Filaments do not steer around obstacles.** A walk that enters the
  film loses the monomers that fall inside it, which leaves a gap in that
  filament.

With `max_tilt_angle` set, `target_shape` is the field of view and the
volume is built wider across the tilt axis, so that every tilt up to that
angle images specimen. Each `n_copies` is scaled by the added area, the
carbon film's `edge_fraction` refers to the field of view, and the picks
and label volumes cover the whole volume.

## Regions

![The same specimen as the hero image, a thin mid-Z slab, painted by component from the run's own ground-truth label volumes.](../../assets/images/cryoet-tomogram-components.png){ width="620" style="display:block;margin:1.2em auto;" }
///caption
The same specimen as the hero image, a thin mid-Z slab, painted by component from the run's own ground-truth label volumes.
///

Once every membrane has been composited, the generator classifies the
volume once, on the composite, into three disjoint regions: `shell`
(bilayer material), `lumen` (the inside of any membrane's solid, including
an organelle cut open by the box), and `cytosol` (everything else). Protein species
declare which of the latter two they belong to; the packer places them
only there.

The classification applies unchanged to one vesicle, several disjoint
ones, or none. The carbon film is also classified as `shell`, the region
into which nothing is packed. See
[Regions & protein packing](packing.md).

## Ground truth

The generator records every placement, and a run writes the following
ground truth beside the density volume:

![Region map, per-instance membrane labels, and per-instance protein/filament/bead labels, all from the same mid-Z slice.](../../assets/images/cryoet-tomogram-ground-truth.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Region map, per-instance membrane labels, and per-instance protein/filament/bead labels, all from the same mid-Z slice.
///

- `regions` (`{filename}_regions.mrc`): `0` cytosol, `1` shell, `2` lumen.
  The written file adds `3` for the carbon film.
- `membrane_labels` (`{filename}_membrane_labels.mrc`): the membrane
  instance a shell voxel belongs to. The first write wins where two
  instances overlap.
- `instance_labels` (`{filename}_protein_labels.mrc`): one id per
  filament, microtubule, bead, target, filler and transmembrane protein
  instance. A filament or microtubule is labelled as one object.
- Picks: copick-style (Ermel et al. 2026) `.ndjson` per species, positions
  and orientations.
  The generator exports targets and filler by default. A species placed both
  as a target and as filler in the same region keeps its filler instances in
  a separate `-filler`-suffixed file.

The names are the generator's attributes, followed by the files
`specter build tomogram` writes. The region and membrane files are written
only when the run has membranes.

Membranes have no picks entry, since a surface has no single position;
`membrane_labels` and `regions` are their ground truth. A membrane instance is merged into
the volume a whole voxel at a time, so its position is snapped to the
nearest voxel before anything uses it; each transmembrane protein's pick is
its surface site offset by that position, and its density is centred on the
pick.

## Limitations

- **Collision is voxel-quantized.** Protein placement tests each
  molecule's rotated footprint against an occupancy grid, which resolves
  a position only to the packing voxel size. Gold fiducials and membrane
  instances are placed as bounding spheres, exact for a bead and
  approximate for a membrane.
- **Instances touch but do not overlap**, and **RSA jams well below close
  packing**, so `filler_occupancy_fraction` is an upper budget. Both are
  described under
  [Regions & protein packing](packing.md#limitations).

## Provenance

Both [CryoTomoSim](https://github.com/carsonpurnell/cryotomosim_CTS)
(CTS; Purnell et al. 2023) and [Polnet](https://github.com/anmartinezs/polnet)
(Martinez-Sanchez et al. 2024) informed `TomogramSpecimenGenerator`. Two
components follow CTS directly: the [gold beads](beads.md) (`gen_beads.m`) and the
[carbon film](carbon-film.md) (`gen_carbon.m`/`carbonshape`). SPECTER
adapts the [transmembrane placement](bilayer.md) construction from
Polnet.

## References

- Ermel, U. H., Schwartz, J., Zhao, Z., Ji, D., Peck, A., Yu, Y.,
  Paraan, M., Carragher, B., Frangakis, A. S., & Harrington, K. I. S.
  (2026). copick: An open dataset interface and toolkit for collaborative
  annotation and analysis of cryo-electron tomography data. *Protein
  Science*, 35(5), e70578.
  [doi:10.1002/pro.70578](https://doi.org/10.1002/pro.70578)
- Martinez-Sanchez, A., Lamm, L., Jasnin, M., & Phelippeau, H. (2024).
  Simulating the cellular context in synthetic datasets for cryo-electron
  tomography. *IEEE Transactions on Medical Imaging*, 43(11), 3742–3754.
  [doi:10.1109/TMI.2024.3398401](https://doi.org/10.1109/TMI.2024.3398401)
  ([polnet source](https://github.com/anmartinezs/polnet))
- Purnell, C., Heebner, J., Swulius, M. T., Hylton, R., Kabonick, S.,
  Grillo, M., Grigoryev, S., Heberle, F., Waxham, M. N., & Swulius, M. T.
  (2023). Rapid synthesis of cryo-ET data for training deep learning
  models. *bioRxiv*.
  [doi:10.1101/2023.04.28.538636](https://doi.org/10.1101/2023.04.28.538636)
  ([CTS source](https://github.com/carsonpurnell/cryotomosim_CTS))
