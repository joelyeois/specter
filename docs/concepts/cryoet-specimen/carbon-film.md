# Carbon support film

![A carbon film summed along Z: a strip of film intruding from the bottom edge of the frame, with a rough, granular rim.](../../assets/images/cryoet-carbon-hero.png){ width="620" style="display:block;margin:1.2em auto;" }
///caption
A carbon film summed along Z: a strip of film intruding from the bottom edge of the frame, with a rough, granular rim.
///

The support film is a roughly planar slab of amorphous carbon with a
circular hole through it. `CarbonFilmGenerator` writes it into the canvas
before any other component, and every later stage is placed around it.

Its geometry is an alpha shape (Edelsbrunner & Mücke 1994) over a jittered
3D point cloud. The rim therefore differs from one z-slice to the next,
with islands and overhangs, which a swept 2D outline would not have.

!!! example "In code"
    This page is the theory behind [Cellular specimens for cryo-ET](../../tutorials/cellular-specimens.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.specimen._carbon` (`CarbonFilmGenerator`, `edge_hole_center`),
    after the carbon model of CryoTomoSim (`gen_carbon.m`, `carbonshape`;
    Purnell et al. 2023).
    `docs-figures/cryoet_specimen_carbon_film.py`
    produces the figures.

## Hole geometry

A Quantifoil R1.2/1.3 grid, widely used for single-particle and cryo-ET
collection, has 1.2 µm holes ([Quantifoil](#references)): a radius of
6000 Å, larger than the field of view of a tomogram. A field of view
therefore lies entirely inside a hole (no carbon), entirely on the carbon,
or across one hole's edge near a frame border. It never contains a whole
hole.

![Left: three hole circles drawn to scale against the field of view. Right: the resulting film at three edge_fraction values.](../../assets/images/cryoet-carbon-hole-geometry.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left: three hole circles drawn to scale against the field of view. Right: the resulting film at three edge_fraction values.
///

`edge_hole_center` solves for the hole centre that places a strip of
carbon of a given width at a given frame edge. It takes `edge_fraction`
(the fraction of the frame covered by carbon) and `edge_side`, and returns
the `hole_center` to use with the physical `hole_radius`. At this scale the
boundary crossing the frame is close to a straight edge, as in
experimental data. The placement is deterministic.

`edge_fraction` also accepts a `(low, high)` range, drawn per run. The
default is `(0.02, 0.05)`. When the volume is built wider than its field of
view for a tilt series (`max_tilt_angle`), the fraction refers to the field
of view.

## The rim

`CarbonFilmGenerator` seeds points uniformly across the frame's
footprint (plus a 50 Å pad, so the rough boundary is not clipped at the
frame's edge) and through the film's thickness, at a fixed
physical seed **density**: `_SEED_VOLUME_PER_POINT` = 18000 Å³/point,
about 26 Å mean spacing. It drops points inside the hole radius, then
displaces every survivor by an isotropic 3D vector whose magnitude is
drawn uniformly from \([0, \texttt{edge\_roughness}]\). An alpha shape
(α = 40 Å) over the result gives the film's solid.

Because the jitter is large relative to the seed spacing, points move
past their neighbours, and the alpha complex yields a boundary that is
correlated at the seed scale and topologically nontrivial:

![Rim detail at edge_roughness 0, 60 and 150 Å.](../../assets/images/cryoet-carbon-roughness.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Rim detail at edge_roughness 0, 60 and 150 Å.
///

At the default of 60 Å, the boundary's radial standard deviation is about
a third of that, roughly 20 Å. `edge_roughness = 0` does not give a clean
circle either: the seeds form a Poisson cloud, so the alpha shape is
already irregular at the seed spacing.

The boundary is constructed in three dimensions, so it differs at
different heights in the slab:

![Three z-slices through the same film, showing different boundaries, detached islands and overhanging lips.](../../assets/images/cryoet-carbon-slices.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Three z-slices through the same film, showing different boundaries, detached islands and overhanging lips.
///

An analytic construction that jitters a circle's radius per angle gives
flat top and bottom faces and a rim that is a function of angle alone, so
every z-slice shares one outline. Scaling the point count with a physical
seed density keeps the rim statistics independent of the volume size and
the voxel size.

## Density

`CarbonFilmGenerator` samples carbon atoms uniformly inside the alpha
shape's tetrahedra and deposits each with a flat weight split trilinearly
over the neighbouring voxels, in place of a per-atom scattering
calculation. The weight is `atom_potential_integral / voxel_size**3`, one
atom's potential integral spread over one voxel's volume, so by the
mean-field relation \(V_0 = n \int V_{\text{atom}}\) the bulk potential
is correct at any placed density and any voxel size. The deposit carries
no per-atom radial structure (see [Limitations](#limitations)).

![Left: mean inner potential at three placed-density fractions against the literature range for amorphous carbon. Right: the rendered film's own voxel histogram.](../../assets/images/cryoet-carbon-calibration.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left: mean inner potential at three placed-density fractions against the literature range for amorphous carbon. Right: the rendered film's own voxel histogram.
///

`CarbonFilmGenerator` places atoms at 0.7× the bulk number density. The
factor is a calibration: the independent-atom model carries no bonding
correction, so full bulk density overshoots the 7.8–9.1 V mean inner
potential reported for amorphous carbon, whose upper end is the 9.09 V
measured by electron holography on a 1.75 g/cm³ film (Wanner et al. 2006).
At 0.7× the film's mean inner potential is about 8.4 V, in agreement with
the 8.56 ± 1.4 V of the same film rendered atom by atom.

## Interaction with everything else

The film is written first, into an empty canvas. The later stages treat
it as follows:

- **Membranes** are placed around it. Placement rejects candidates by
  bounding sphere, so the rendered shape of an irregular organelle can
  still reach the film; the part of an instance's density that would fall
  on carbon is zeroed before merging, so the volume and that instance's
  shell label agree.
- **Filaments and microtubules** are placed without reference to it, and
  the monomers or dimers that fall inside the film are then dropped (see
  [Filaments](filaments.md)).
- **Beads and protein fill** avoid it through the region classifier,
  which assigns the film's density to `shell`, where nothing is packed.
  When the run has membranes and so writes `{filename}_regions.mrc`, the
  film receives its own class there, 3, which separates it from bilayer.

## Parameters at a glance

| Parameter | Meaning | Default |
|---|---|---|
| `thickness` | Film thickness, Å | 150.0 |
| `hole_radius` | Real physical hole radius, Å | 6000.0 (Quantifoil R1.2/1.3) |
| `edge_fraction` | Fraction of the frame that ends up carbon; scalar or `[low, high]` | (0.02, 0.05) |
| `edge_side` | Which frame edge the carbon enters from: `left`/`right`/`top`/`bottom`/`random` | `random` |
| `edge_roughness` | Rim jitter magnitude, Å | 60.0 |

The alpha radius (40 Å), the seed density, the lateral pad and the 0.7×
placed-density fraction are fixed: each is a calibration or part of the
algorithm, and none describes a specimen.

A run accepts at most one `[[carbon_film]]` table.

## Limitations

- **No graphene or gold-foil supports**, and no fenestrated or lacey
  carbon: one circular hole in an amorphous slab.
- **The slab is flat.** Real films buckle and wrinkle; the only z
  structure here is the seed-cloud jitter.
- **No filament steering.** Monomers inside the film are dropped; a
  filament is not routed around it.
- **Deposition has no per-atom radial structure.** A support film is not
  resolved at that scale, and the flat deposit gives the same bulk
  potential at about one fortieth of the cost of rendering each atom.

## References

- Edelsbrunner, H., & Mücke, E. P. (1994). Three-dimensional alpha shapes.
  *ACM Transactions on Graphics*, 13(1), 43–72.
  [doi:10.1145/174462.156635](https://doi.org/10.1145/174462.156635)
- Purnell, C., Heebner, J., Swulius, M. T., Hylton, R., Kabonick, S.,
  Grillo, M., Grigoryev, S., Heberle, F., Waxham, M. N., & Swulius, M. T.
  (2023). Rapid synthesis of cryo-ET data for training deep learning
  models. *bioRxiv*.
  [doi:10.1101/2023.04.28.538636](https://doi.org/10.1101/2023.04.28.538636)
  ([CTS source](https://github.com/carsonpurnell/cryotomosim_CTS))
- Quantifoil. Quantifoil circular holes: product specification (R1.2/1.3,
  1.2 µm holes at 1.3 µm spacing).
  [quantifoil.com](https://www.quantifoil.com/products/quantifoil/quantifoil-circular-holes)
- Wanner, M., Bach, D., Gerthsen, D., Werner, R., & Tesche, B. (2006).
  Electron holography of thin amorphous carbon films: Measurement of the
  mean inner potential and a thickness-independent phase shift.
  *Ultramicroscopy*, 106(4–5), 341–345.
  [doi:10.1016/j.ultramic.2005.10.004](https://doi.org/10.1016/j.ultramic.2005.10.004)
