# Generate a micrograph

`specter simulate micrograph` simulates a cryo-EM micrograph: many copies of
one structure placed through a slab of amorphous ice and imaged as a single
exposure. It uses the forward model of
[`specter simulate particles`](particle-stack.md); the difference is the
field of view and what fills it.

## Basic usage

The structure is the only required setting:

```bash
specter simulate micrograph --pdb_source 6bdf --micrograph_size 1536
```

The command writes `micrographs/micrographs.mrcs` and
`micrographs/micrographs.star` under the working directory: one 1536 × 1536
pixel micrograph at 1 Å/pixel of 6BDF copies in 500 Å of ice, at a defocus
drawn from 0.5–1.5 µm and 20 e⁻/Å².

**Requirements.** A CUDA GPU is recommended; the default `device = "cuda"`
falls back to the CPU with a warning. The 1536-pixel field above takes about
10 s on one NVIDIA L40 once the structure is cached. The default field is 4096 pixels, which propagates about seven
times as many pixels per slice and takes correspondingly more time and
memory, so a first run is better made at a smaller `micrograph_size`. The
default `shtyrov` scattering factors need a Monomer Library to type every
atom; see
[Installation](../installation.md#monomer-library-for-shtyrov-scattering-factors).

### Running from a config

`--config` is optional, and any flag given with it overrides the
corresponding field. The example configs are in the repository under
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs) and are
not installed with the package:

```bash
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/micrograph.toml
specter simulate micrograph --config micrograph.toml --n_micrographs 5
```

`configs/micrograph.toml` lists every field with its default and is the file
to copy and edit; see [Configure a run](configuration.md). The run below,
from a checkout of the repository with a fixed seed, wrote the micrograph
shown:

```bash
--8<-- "docs-includes/cli-guides/micrograph-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/micrograph-run.txt"
--8<-- "docs-includes/cli-guides/micrograph-output.txt"
```

![A 1536 px micrograph written by specter simulate micrograph, a zoomed region, and its power spectrum.](../assets/images/cli-guides/micrograph-image.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The micrograph low-pass filtered to 15 Å (left), the boxed 400 Å region at
8 Å (centre), and the power spectrum of the unfiltered image (right). The
6BDF (Berman et al. 2000; Campbell et al. 2015) copies sit in 500 Å of
amorphous ice; at 20 e⁻/Å² they are faint in a single exposure, while the Thon rings and the ice's 3.7 Å ring are clear in
the spectrum.
///

![The rotationally averaged power spectrum of the micrograph with the predicted CTF zeros.](../assets/images/cli-guides/micrograph-spectrum.png){ width="700" style="display:block;margin:1.2em auto;" }
///caption
The rotationally averaged power spectrum, with the zeros of
\(\sin\chi\) for the micrograph's sampled defocus of 1.00 µm and the
config's 2 mm \(C_s\) (dotted). The minima fall on the predicted zeros,
and the broad maximum near 0.27 Å⁻¹ is the ice.
///

## Common options

- **Specimen**: `pdb_source`, `assembly`, `n_pixels` (the box of the 3D
  particle potential), `pixel_size` and `ice_thickness`.
- **Field of view**: `micrograph_size`, the side of the square output image
  in pixels, independent of `n_pixels`. One particle's potential is rendered
  at `n_pixels`, and copies of it are placed across the field.
- **Microscope**: `voltage`, `dose` (the total dose of the micrograph),
  `defocus`, `cs`, `alpha`.
- **Dataset**: `n_micrographs`, the number of independent micrographs in one
  run. Each has its own specimen, ice, defocus and noise.
- **Models**: `scattering_model`, `noise_model` and `detector_model`, with the
  choices of [particle generation](particle-stack.md#common-options).
- **Crowding**: `crowd_min_distance` is the minimum distance between copies.
  It defaults to the structure's largest diameter, and 0 disables crowding.
  `water_air_interface` (on by default) concentrates the copies at the two
  ice surfaces. `packing_backend = "shape"` collides the molecular footprints
  in place of bounding spheres and reaches a higher density.
- **Reproducibility**: `seed` fixes the specimen, the sampled imaging
  parameters and the noise. An unset seed is drawn and printed.
- **Post-processing**: `normalize_micrographs` (off by default).
- **Job tracking**: `--project` or `--job_id` records the run as a numbered
  job; see [Manage jobs](jobs.md).

The remaining settings, including the phase plate and the absorption fields,
are in the [command reference](../api/cli/simulate.md#specter-simulate-micrograph);
those under `[advanced]` in the TOML are in its
["Advanced: ..."](../api/cli/simulate.md#specter-simulate-micrograph-advanced-structure-and-potential)
panels.

## Output

The results are written to `output_dir` as `<filename>.mrcs`, an
`(n_micrographs, H, W)` stack, and `<filename>.star`, with one row per
micrograph: voltage, pixel size, CTF parameters, dose and coincidence radius.
`save_exitwaves` and `save_clean_exitwaves` also write the exit wave before
the detector, as for
[particle stacks](particle-stack.md#inspecting-the-forward-model-exit-waves).

## Ice thickness profiles

A micrograph spans a field large enough for the geometry of the ice film to
be visible across it. Vitrified ice is a meniscus pinned to the rim of a foil
hole, not a flat slab (Noble et al. 2018), and a micrograph taken off-centre
in the hole sees a thickness ramp across its field. `ice_profile` selects one
of three shapes:

- **`flat`** (default): a uniform slab of `ice_thickness`.
- **`wedge`**: the thickness ramps linearly across the field, from the low
  value of `ice_thickness_range` to its high value, along the direction set
  by `ice_profile_angle`.
- **`meniscus`**: the radial thickness profile of a foil hole of
  `ice_hole_radius`, as thick as `ice_rim_thickness` at the rim, with the
  field of view placed by `ice_hole_offset`. The film is nearly flat near the
  hole's centre and thickens sharply near the rim. A micrograph is a small
  patch of the hole, so `ice_hole_offset` decides whether a field is flat,
  wedged or strongly curved.

Each geometry is a few flags on the command. The four runs in the figure
below share the rest of the command line, a 2048 Å field at 2 Å per pixel:

```bash
specter simulate micrograph --pdb_source 6bdf \
    --micrograph_size 1024 --pixel_size 2 --defocus 15000 --dose 40 --seed 0 \
    <profile flags>
```

| Geometry | Profile flags |
|---|---|
| flat | `--ice_thickness 500` |
| wedge | `--ice_profile wedge --ice_thickness_range 250,900 --pad_fft true` |
| meniscus | `--ice_profile meniscus --ice_thickness 500 --ice_rim_thickness 1500 --ice_hole_offset 4500,0 --pad_fft true` |
| tilted | `--ice_thickness 500 --ice_tilt 0.1 --pad_fft true` |

![The four ice geometries: the thickness over the field, a cross-section of the film through the centre row, and the micrograph each command wrote.](../assets/images/cli-guides/micrograph_profiles.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Top: the ice thickness over the field. Middle: the film's two surfaces in a
cross-section through the centre row, relative to the middle of the box.
Bottom: the micrograph each command wrote, low-pass filtered to 15 Å for
display. A thicker column absorbs more electrons and records fewer counts, so
the wedge and the meniscus darken towards their thick side; the tilted film
keeps its thickness, and its image is that of the flat film.
///

`ice_hole_offset` is the position of the hole's centre relative to the
field. A 1.2 µm hole is much larger than a micrograph, so the offset decides
which part of the meniscus the field samples:

![A cross-section of a 1.2 µm foil hole with its meniscus, and the two fields of view at the centre and 4500 Å off-centre.](../assets/images/cli-guides/micrograph_profiles-hole.png){ width="800" style="display:block;margin:1.2em auto;" }
///caption
The meniscus of the figure above across its whole hole, 500 Å thick at the
centre and 1500 Å at the rim, with the support film in grey. A field at the
centre of the hole sees a nearly flat film; the field 4500 Å off-centre,
used above, sees a film that thickens by about 500 Å across it.
///

`ice_tilt` is independent of the three modes. It slopes the mid-plane of the
ice slab and leaves the thickness unchanged, which is a tilted specimen as
distinct from a wedge. `ice_tilt` and `ice_profile` compose, so a tilted
meniscus is expressible.

A profile has three consequences:

- **The thickest column sets the depth of the box.** `nz` holds the deepest
  part of the film over the whole field, so a 250–900 Å wedge costs as much
  to propagate as a uniform 900 Å slab (see
  [Performance and memory](performance.md#cost-of-an-ice-profile)).
- **The nominal defocus refers to the scattering centroid of the ice.** That
  is the thickness-weighted mean height of the film, the plane a CTF fit of
  the micrograph reports. The vacuum a profile leaves in the box does not
  move it: for a level film it is the midplane of the box, as for a flat
  slab. Only a film that is tilted (`ice_tilt`) and thicker on one side moves
  it, and `IceProfile.centroid` accounts for that.
- **A `wedge` needs `pad_fft = true`.** Multislice propagates by FFT, so the
  field is implicitly periodic and the wave leaving one edge re-enters at the
  opposite one. A flat slab tiles without a seam, because the ice at one edge
  is statistically identical to the ice at the other. The periodic extension
  of a wedge has a thickness step equal to the full span of
  `ice_thickness_range`, and signal crossing that step carries thick-ice
  contrast into the thin edge and the reverse. The command warns when a wedge
  or a nonzero `ice_tilt` runs without padding, and from Python a `Sample`
  with such a profile pads by default.

In a 250–900 Å wedge at 8000 Å defocus without padding, the outer eighth of
the field on each side reaches 1.6 times the contrast of the interior.
Padding removes the excess and leaves the interior unchanged. The reach of
the effect is the defocus delocalization
\(\lambda\,\Delta f\,k_\mathrm{max}\), which grows with defocus: about 10 px
at 1000 Å, 79 px at 8000 Å and 148 px at 15000 Å for 1 Å pixels. Padding
quadruples the propagation memory, so it is off by default for a flat slab.

The same applies to a `meniscus`. The artifact scales with the thickness
difference between opposite edges of the field, not with the variation
inside it. A field centred on its hole is symmetric and needs no padding.
The field 4500 Å off-centre in the figure above is 1348 Å thick at one edge
and 836 Å at the other; run without padding, its left and right edges show
bright bands, which `--pad_fft true` removes.

## Preferred orientations

`orientation_distribution_path` names a viewing-direction distribution: a
histogram table, a CryoSPARC viewing direction distribution `.bild` file, or
a CryoSPARC `.cs` or RELION `.star` file from a 3D refinement. Every particle
in the field draws its viewing direction from that distribution and a
uniformly random in-plane angle. The field is untilted, so the beam direction
is the ice normal, and the distribution is that of the particle faces
presented to the ice surfaces. The file formats and the limitations are those
of the particle-stack command; see
[Preferred orientations](particle-stack.md#preferred-orientations).

The orientation of a particle does not depend on its depth. With
`water_air_interface`, particles concentrate at the two surfaces, and all of
them, at a surface or in the bulk, draw from the one distribution. With
`packing_backend = "shape"`, each particle takes one of `n_orientations`
cached draws.

## Absorption, radiation damage and solvent motion

The command models the absorption and exposure physics of
[particle generation](particle-stack.md#absorption-radiation-damage-and-solvent-motion),
with the same fields.

- **Absorption**: `absorption_model = "inelastic_mfp"` replaces the
  amplitude-contrast ratio with an imaginary potential derived from measured
  inelastic mean free paths (`inelastic_mfp_solvent`,
  `inelastic_mfp_specimen`) and, optionally, the elastic loss beyond an
  `objective_aperture`. `alpha` is then set to 0, including in the `.star`
  file. The field is read off the specimen before its ice is added, with the
  occupancy that weights the ice. Multislice only. See
  [Scattering](../concepts/scattering/index.md#mean-free-path-absorption-support).
- **Radiation damage**: `dose_envelope_target = "specimen"`, with
  `dose_envelope = true`, damages the specimen's contrast against its ice and
  leaves the ice undamaged, in place of filtering the whole image. Each
  micrograph's specimen is built for its own dose. See
  [Aberrations](../concepts/aberrations.md).
- **Solvent motion**: `ice_motion_variance` filters the ice to what survives
  the summed exposure. It requires `dose_envelope_target = "specimen"` when
  `dose_envelope` is on. See [Ice structure](../concepts/ice.md).

Each of these adds host memory at micrograph scale; see
[Performance and memory](performance.md#slab-wise-assembly).

## Compute

The command runs on one device (`cpu`, `cuda` or `cuda:0`), or divides its
micrographs among several GPUs (`0,1,2,3`); see
[Micrographs on several GPUs](performance.md#micrographs-on-several-gpus). The
specimen is built and propagated one z-slab at a time, so device memory does
not grow with the depth of the ice, and `crowd_chunk_size` is best left at
its default of 1. [Performance and memory](performance.md#micrographs)
describes the assembly, the settings that hold the whole volume in host
memory, and the chunking.

## Using it from Python

`run_micrograph(config)` (`specter.pipelines`) is the function the command
calls. It takes a `MicrographConfig`, built directly or loaded with
`specter.config.load_config`. For the same workflow with the
`specter.imaging` objects, see [Micrographs](../walkthrough/micrographs.md).

## See also

- [Generate a particle stack](particle-stack.md): the single-particle
  counterpart of this page.
- [Ice structure](../concepts/ice.md): the physics behind `ice_model` and the
  amorphous ice generator.
- [Performance and memory](performance.md): assembly, chunking and memory.
- [Configure a run](configuration.md): how configs and flags combine.
- [Manage jobs](jobs.md): recording runs under a project name.

## References

- Berman, H. M., Westbrook, J., Feng, Z., Gilliland, G., Bhat, T. N.,
  Weissig, H., Shindyalov, I. N., & Bourne, P. E. (2000). The Protein Data
  Bank. *Nucleic Acids Research*, 28(1), 235–242.
  [doi:10.1093/nar/28.1.235](https://doi.org/10.1093/nar/28.1.235)
- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Noble, A. J., Dandey, V. P., Wei, H., Brasch, J., Chase, J., Acharya, P.,
  et al. (2018). Routine single particle CryoEM sample and grid
  characterization by tomography. *eLife*, 7, e34257.
  [doi:10.7554/eLife.34257](https://doi.org/10.7554/eLife.34257)
