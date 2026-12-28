# Generate a tilt series

`specter simulate tiltseries` images a specimen volume as a tilt series. At
each tilt angle it adds amorphous ice, scatters the beam through the volume
(multislice by default), applies the CTF and the accumulated dose, and
records the image on a detector model. It writes a `.mrcs` tilt stack and a
RELION-style (Scheres 2012) `.star` file. The volume comes from
[`specter build tomogram`](build-tomogram.md), which either runs first or is
chained into this command.

## Basic usage

One command builds a cellular specimen and images it. It needs the two
example configs, which are in the repository under
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs) and are
not installed with the package:

```bash
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/tiltseries.toml
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/tomogram.toml
specter simulate tiltseries \
    --config tiltseries.toml \
    --tomogram_config tomogram.toml \
    --n_tilts 41 \
    --min_tilt_angle -60 --max_tilt_angle 60
```

`--tomogram_config` builds the specimen exactly as
`specter build tomogram --config tomogram.toml` does, writes it to
`tomograms/`, and passes the volume to the tilt series, which is written to
`tiltseries/tilt_series.mrcs` and `tiltseries/tilt_series.star`.

**Requirements.** The shipped specimen is 1500 × 6000 × 6000 Å at 5 Å/voxel
(300 × 1200 × 1200 voxels). On one GPU the build takes 50 s and the 41 tilts
5 min 28 s, and the tomogram with its label volumes occupies 4.3 GB on disk.
A CUDA GPU is recommended; the default `device = "cuda"` falls back to the
CPU with a warning, and the run is then slower. The build fetches 26
structures from the PDB on first use and needs a Monomer Library for complete
atom typing; see
[Installation](../installation.md#monomer-library-for-shtyrov-scattering-factors).
Fewer tilts (`--n_tilts`) shorten a first run in proportion.

The same run from a checkout of the repository, with a fixed seed:

```bash
--8<-- "docs-includes/cli-guides/tilt_series-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/tilt_series-run.txt"
```

The `.star` file holds one row per tilt:

```{ .text .output }
--8<-- "docs-includes/cli-guides/tilt_series-output.txt"
```

![Five of the 41 tilts, whole field and central region.](../assets/images/cli-guides/tilt_series-gallery.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Five of the 41 tilts, each at 2.2 µm defocus and 3 e⁻/Å². Top: the whole
6000 Å field, low-pass filtered to 40 Å, where the membranes are dark
outlines and the carbon film is the dark region at the left. Bottom: the
central 2000 Å at 20 Å. A tilted view spans more of the specimen's x extent
than the volume holds; the volume is reflect-padded to cover it, so at
±60° the film's edge appears together with its mirror image.
///

### Imaging an existing volume

A volume that `specter build tomogram` has already written, or any
scattering-potential volume, is imaged with `--volume_path`:

```bash
specter simulate tiltseries \
    --volume_path tomograms/tomogram.mrc \
    --voxel_size 5.0 \
    --n_tilts 41 \
    --min_tilt_angle -60 --max_tilt_angle 60
```

`voxel_size` must equal the voxel size the volume was built at. It is not
read from the file. One of `--volume_path` and `--tomogram_config` is
required, and `--config` is optional: every other setting has a built-in
default. See
[Chaining with `specter build tomogram`](#chaining-with-specter-build-tomogram)
for the two forms in detail.

## Common options

- **Specimen**: `volume_path`, a `.mrc`, `.mrcs` or `.pt` volume in
  scattering-potential units (not a density map), and `voxel_size`
  (Å/voxel).
- **Microscope**: `voltage` (kV), `dose_per_tilt` (e⁻/Å² per tilt, not the
  total dose), `n_frames` (movie frames per tilt, used by the
  coincidence-loss model), `cs` (mm), and `alpha` (amplitude contrast
  ratio).
- **Defocus**: `defocus` (Å, positive is underfocus), the same at every
  tilt.
- **Tilt geometry**: `min_tilt_angle`, `max_tilt_angle` (degrees) and
  `n_tilts` span an evenly spaced series, recorded in the order `tilt_scheme`
  gives; `tilt_angles` lists the angles instead (see
  [Acquisition order](#acquisition-order)). `tilt_axis` (`x` or `y`) is the
  in-plane axis the specimen rotates about. A tilt axis at an arbitrary
  angle requires the Python API; see
  [Beyond angles: real tilt geometry](#beyond-angles-real-tilt-geometry-quaternions-and-aretomo3).
- **Models**: `scattering_model` (`multislice` is the default and the most
  accurate; `firstborn`, `projection` and `ctf` are faster approximations,
  see [Scattering](../concepts/scattering/index.md)), `noise_model`
  (`poisson` or `none`), and `detector_model` (`none`, `perfect`,
  `k3_300kv`, `k3_200kv`, `k2_300kv`, `falcon4i_300kv`, `falcon4i_200kv`,
  `falcon3ec_300kv`).
- **Field of view**: `micrograph_size`, the side of the square tilt image in
  pixels. It defaults to the xy extent of the specimen volume, or to the
  field of view recorded in the header of a volume built with
  `max_tilt_angle`.
- **Reproducibility**: `seed` fixes the ice and the noise, and seeds the
  tomogram that `--tomogram_config` builds when that config sets no seed of
  its own. An unset seed is drawn and printed.
- **Specimen deformation**: `deformation_model` (`none` by default, `dome`
  or `random`) bends the specimen as the beam exposes it; see
  [Bending the specimen](#bending-the-specimen).
- **Job tracking**: `--project` or `--job_id` records the run as a numbered
  job, and passes the project to a chained tomogram build; see
  [Manage jobs](jobs.md).

The [command reference](../api/cli/simulate.md#specter-simulate-tiltseries)
documents every field, including the phase plate.

## Output

The command writes `{filename}.mrcs`, the `(n_tilts, H, W)` tilt stack, and
`{filename}.star`, with one row per tilt: voltage, pixel size, CTF
parameters, dose, coincidence radius and tilt angle. The geometry is also
written in the formats of AreTomo3, IMOD and RELION 5 (see
[Geometry files](#geometry-files)). `save_exitwaves` also
writes the complex exit wave as `{filename}_exitwave_magnitude.mrcs` and
`{filename}_exitwave_phase.mrcs` (`clean_exitwave_*` when
`ice_model = "none"`). `normalize_tilt_series` normalizes each tilt image to
zero mean and unit standard deviation before saving.

A bent series also writes its ground truth; see
[Bending the specimen](#bending-the-specimen).

### Geometry files

These files give the true geometry of the series, one row per image in the
order of the stack, so that it can be reconstructed without being aligned:

| File | Read by | Holds |
| --- | --- | --- |
| `{filename}.aln` | AreTomo3, `specter reconstruct tomogram` | Tilt angle (`TILT`), tilt-axis angle (`ROT`) and image shift in pixels (`TX`, `TY`). |
| `{filename}_CTF.txt` | AreTomo3, `specter reconstruct tomogram` | Defocus (Å), astigmatism, phase shift and defocus hand. |
| `{filename}_TLT.txt` | AreTomo3 | Tilt angle and acquisition number. |
| `{filename}.xf` | IMOD | The rotation that brings the tilt axis onto y, and the image shift in pixels. |
| `{filename}.tlt` | IMOD | Tilt angle. |
| `{filename}.star` | RELION 5 | Tilt angles (`rlnTomoXTilt`, `rlnTomoYTilt`, `rlnTomoZRot`), image shift in Å (`rlnTomoXShiftAngst`, `rlnTomoYShiftAngst`), defocus and pre-exposure. |
| `{filename}_tomograms.star` | RELION 5 | One row for the series: microscope settings, defocus hand, the size of the specimen volume and the path of `{filename}.star`. |

The shifts are zero, since the simulated images are aligned. AreTomo3
reconstructs from these files with `-Cmd 2`, given the stack under the same
name with an `.mrc` extension; its `-FlipVol 1` reverses the z axis of the
volume. IMOD takes `.xf` in `newstack -xform` and `.tlt` in
`tilt -TILTFILE`.

RELION 5 (Burt et al. 2024) takes `{filename}_tomograms.star` as its tomogram
set. The paths in the two `.star` files are relative to the output directory,
which is therefore the directory to run RELION from. RELION's tomogram has the
axes of the specimen volume, so the position of a particle in voxels of that
volume is its `rlnCoordinateX`, `rlnCoordinateY` and `rlnCoordinateZ`. RELION
measures the tilt in the opposite sense to SPECTER, so `rlnTomoXTilt` and
`rlnTomoYTilt` hold minus the tilt angle, and `specterTiltAngle` holds the
angle itself.

A geometry error is introduced by editing a copy of these files before the
reconstruction, which leaves the images correct and the recorded geometry
wrong, as an imperfect alignment does. One simulated series therefore serves
any number of error levels:

```python
import numpy as np

rng = np.random.default_rng(0)
lines = open("tiltseries/tilt_series.aln").read().splitlines()
with open("tiltseries/perturbed.aln", "w") as f:
    for line in lines:
        if not line.startswith("#"):
            row = line.split()
            row[3] = f"{float(row[3]) + rng.normal(0, 1.0):.3f}"  # TX, pixels
            row[4] = f"{float(row[4]) + rng.normal(0, 1.0):.3f}"  # TY, pixels
            row[9] = f"{float(row[9]) + rng.normal(0, 0.1):.4f}"  # TILT, degrees
            line = "  ".join(row)
        f.write(line + "\n")
```

An error in the defocus is introduced in the same way in `_CTF.txt`. For
RELION, the columns of `{filename}.star` are edited instead. The
standard deviations above illustrate the edit and are not measured values.

## Chaining with `specter build tomogram`

The specimen build and the imaging run together in one command or
separately in two.

**One command.** `--tomogram_config` names a `specter build tomogram` config.
The specimen is built first, written with its picks and segmentation to that
config's own `output_dir` and `filename`, and used as the volume of the
run. The species, membrane and filament settings come from the tomogram
config, whose per-field flags are not available through
`specter simulate tiltseries`; the imaging settings come from `--config` and
the flags of this command. `--tomogram_config` and `volume_path` are mutually
exclusive, and giving both is an error.

A tilted view spans more of the specimen than the volume holds across the
tilt axis. The series reflect-pads the volume to cover the difference, so at
±60° a feature near the edge, such as the edge of the carbon film in the
figure above, appears together with its mirror image. A tomogram built with
`max_tilt_angle` holds that extent itself and is not reflect-padded; see
[Building for a tilt series](build-tomogram.md#building-for-a-tilt-series).
Without `--micrograph_size`, the series then images the field of view
recorded in the header of the volume.

`--tomogram_config` builds exactly one tomogram. `n_tomograms` is a flag of
`specter build tomogram` only and is rejected in a config.

**Two commands.** Building first gives control over the path of the volume,
allows several tomograms, and allows one volume to be imaged several ways:

```bash
specter build tomogram --config tomogram.toml \
    --output_dir tomograms --filename tomogram

specter simulate tiltseries --config tiltseries.toml \
    --volume_path tomograms/tomogram.mrc
```

For several tomograms, `specter build tomogram --n_tomograms N` writes
`output_dir/0001/`, `0002/` and so on (see
[Multiple tomograms](build-tomogram.md#multiple-tomograms)), and
`specter simulate tiltseries --volume_path ...` runs once per subdirectory.

## Bending the specimen

Irradiation releases the stress a vitrified film is frozen with, and the
film bends out of its plane during the first few e⁻/Å² of exposure (Brilot
et al. 2012). A tilt series records the specimen many times, so its early
tilts see the bend part-way through and the later ones see all of it, each
from its own angle. `deformation_model` simulates this. The bend is defined
once, in the frame of the specimen, and every tilt images the specimen as
far as it had bent when that tilt was recorded.
[Specimen deformation](../concepts/specimen-deformation.md) gives the model.

A bent series is two commands: a specimen built wide enough for the tilt
range, and the series with a deformation model.

```bash
--8<-- "docs-includes/cli-guides/tilt_series-deformation-command.txt"
```

The specimen is built with `max_tilt_angle` so that the volume holds all the
material a tilted view passes through (see
[Building for a tilt series](build-tomogram.md#building-for-a-tilt-series)).
A volume that is only as wide as the field is extended by mirroring its
edges instead. The bend is drawn over the extended volume, so the mirrored
flanks bend with the rest, but they repeat the material near the edge.

| Field | Meaning |
|---|---|
| `deformation_model` | `dome`: a film over a circular support hole, clamped at its rim. `random`: a smooth random deflection with no support geometry, for a cell or a lamella. `none` (default): a rigid specimen. |
| `deformation_height` | Scale of the bend in Å: the dome's central deflection, or the RMS of the random deflection. Required with a model. Brilot et al. (2012) measured 150–250 Å over holey carbon; Naydenova et al. (2020) measured below 1 Å on gold foil with narrow holes. |
| `deformation_hole_radius` | `dome`: radius of the support hole in Å (default 6000, a 1.2 µm hole). |
| `deformation_hole_offset` | `dome`: centre of the hole relative to the centre of the volume, `x,y` in Å. It decides whether the field sees the crown of the dome, its flank or its rim. |
| `deformation_correlation_length` | `random`: length over which the deflection decorrelates, in Å (default 10000). |
| `deformation_burst_dose` | Exposure in e⁻/Å² over which the bend develops (default 2). |
| `deformation_labels` | Label volume whose objects move as rigid bodies instead of straining with the film. Default: the `_protein_labels.mrc` that `specter build tomogram` writes beside the volume. |
| `deformation_picks_dir` | Directory of copick `.ndjson` picks, written again per tilt as the bend moved them. |

The figures below come from the commands above at 13 tilts, imaged once
rigid and once bent from the same seed and without shot noise, so that the
difference between the two runs is the bend alone.

![The deflection of the midplane over the volume, the fraction of the bend each tilt imaged against exposure, and the displacement of the picks per tilt.](../assets/images/cli-guides/tilt_series-deformation.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left: the deflection `{filename}_deflection.mrc` over the whole volume, with
the field of view dashed. The volume is wider than the 1.2 µm hole across
the tilt axis, and the film over the support stays flat. Centre: the
fraction of the bend each tilt imaged, against the exposure accumulated at
the middle of that tilt. Right: how far the picks inside the field moved,
per tilt, about 140 Å upwards and 15 Å sideways at the median once the bend
is complete. The bend lifts the specimen; the lateral motion is the slope of
the film acting on material above and below its midplane.
///

A vertical displacement is invisible at 0° and appears as a lateral shift
in a tilted view, of about the displacement times the sine of the tilt
angle. Measured by correlating patches of the bent tilts against the rigid
ones, the image moves by a median of 51 Å at −60°, where the series had
reached half of its bend, 4 Å at 0°, and 68 Å at +60°, up to 171 Å near the
crown of the dome:

```{ .text .output }
--8<-- "docs-includes/cli-guides/tilt_series-deformation-shifts.txt"
```

![The bent tilts at −60°, 0° and +60°, with arrows showing how far each patch moved against the rigid series.](../assets/images/cli-guides/tilt_series-deformation-tilts.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The bent series at −60°, 0° and +60°, low-pass filtered to 25 Å, with the
shift of each 800 Å patch against the rigid series drawn at four times its
length. The −60° tilt was recorded first and saw 0.53 of the bend. At high
tilt the outer patches see the film near and beyond the rim of the hole,
where the dome falls to zero.
///

### Ground truth

A bent series writes, beside its tilts:

- `{filename}_deflection.mrc`: the full midplane deflection in Å, on the xy
  grid of the volume.
- `{filename}_deformation.json`: the parameters, the seed, the origin voxel,
  the number of rigid bodies, the kinematics in words, and for each tilt its
  angle, the exposure at its middle and the fraction of the bend it imaged.
- `{filename}_picks/tilt_NNN/`: with `deformation_picks_dir` set, each pick
  file again per tilt, with positions displaced and orientations turned as
  that tilt imaged them.

The record of the run above begins:

```{ .json .output }
--8<-- "docs-includes/cli-guides/tilt_series-deformation-json.txt"
```

A bend adds to the cost of a series. On one NVIDIA L40, imaging a
field-sized volume of this specimen at 13 tilts took 4.0 min bent against
2.6 min rigid.

From Python, the same bend is a `specter.settings.Deformation` passed to
`TiltSeries(deformation=...)`, with an optional `rigid_bodies` label volume;
`TiltSeries.displaced` and `TiltSeries.rotation` give where any specimen
point is, and how it is turned, at each tilt.

## Acquisition order

The dose a specimen has received before a tilt is the summed dose of the
tilts recorded before it. The order of acquisition therefore decides which
angles are damaged (`dose_envelope`) and how far the specimen has bent at each
of them (`deformation_model`). With both off, the order changes only the noise
drawn for each tilt.

- `tilt_scheme = "sequential"` (default) records one sweep from
  `min_tilt_angle` to `max_tilt_angle`.
- `tilt_scheme = "dose_symmetric"` (Hagen et al. 2017) starts at the tilt
  nearest zero and works outwards, alternating sides with the positive angle
  first, so that the low tilts are recorded before the specimen is damaged.
- `tilt_angles` lists every angle in acquisition order, for grouped,
  bidirectional, off-zero or uneven series. It replaces `min_tilt_angle`,
  `max_tilt_angle`, `n_tilts` and `tilt_scheme`; setting one of these to
  anything but its default beside it is an error.

```bash
specter simulate tiltseries --volume_path tomograms/tomogram.mrc \
    --tilt_scheme dose_symmetric --dose_envelope true
specter simulate tiltseries --volume_path tomograms/tomogram.mrc \
    --tilt_angles 0,3,6,-3,-6,9,12,-9,-12 --dose_envelope true
```

The stack and the `.star` file are written in acquisition order, not sorted by
angle. The `specterTiltAngle` column gives the angle of each image.

## Advanced options

- **Envelopes**: `convergence_angle` (mrad) is unset by default, which
  disables the spatial-coherence envelope. `cc` (mm, chromatic aberration
  coefficient) defaults to 2.7 and, with `energy_spread` (0.7 eV FWHM),
  `deltaV_V` and `deltaI_I`, sets the focal spread each tilt image is summed
  over (`temporal_coherence = "integrated"`; `"envelope"` applies it as an
  envelope on the CTF). `cc = 0` disables it. `dose_envelope` applies the
  Grant & Grigorieff (2015) radiation-damage envelope per tilt: each tilt is
  an exposure of `dose_per_tilt` taken after the summed dose of the tilts
  before it, in [acquisition order](#acquisition-order). See
  [Aberrations](../concepts/aberrations.md).
- **Radiation damage on the specimen**: `dose_envelope_target = "specimen"`
  damages the specimen's contrast against its ice in place of the whole
  image, so the ice keeps its structure. Each tilt is damaged by its own dose
  after the pre-exposure of the tilts before it. See
  [Aberrations](../concepts/aberrations.md).
- **Absorption**: the Absorption panel (`[absorption]` in the TOML).
  `absorption_model = "inelastic_mfp"` replaces the amplitude-contrast ratio
  with an imaginary potential derived from measured inelastic mean free paths
  (`inelastic_mfp_solvent`, `inelastic_mfp_specimen`) and, optionally, the
  elastic loss beyond an `objective_aperture`. `alpha` is then set to 0,
  including in the `.star` file. The field is a second volume of the padded
  size and follows the specimen through every tilt. Multislice only. See
  [Scattering](../concepts/scattering/index.md#mean-free-path-absorption-support).
- **Solvent motion**: `ice_motion_variance` filters the ice to what survives
  each tilt's own exposure. With one dose on every tilt, one filtered ice
  volume serves the series; with per-tilt doses (Python API), the ice is kept
  as its 3D spectrum and filtered per tilt. See
  [Ice structure](../concepts/ice.md).
- **Ice**: `ice_model` is `"gd"` (default; crops of the cached
  `GradientSKIcemaker` configurations in `IceBank`), `"random"` (uniformly
  random water positions from `RandomIcemaker`), or `"none"`.
  `ice_cache_dir` replaces the bundled library, and `ice_relax_steps` runs
  local ML-BOP (Chan et al. 2019) relaxation of the seams between crops for
  `"gd"` (0 by default). See [Ice structure](../concepts/ice.md).
- **`coincidence_radius`**: the exclusion radius of the coincidence-loss
  model, in pixels (the exclusion area is πr²), for direct detectors.
- **`pad_fft`**: gives the multislice canvas a 32 px zero-filled margin so
  that the FFT does not join the opposite edges of the frame, which under
  tilt cross the slab at different depths. On by default.
- **`interpolation`**: how each tilt reads the volume between its voxels.
  `"cubic"` (default) is a cubic B-spline and `"linear"` is trilinear. See
  [Specimen deformation](../concepts/specimen-deformation.md#sampling-the-bent-specimen).

`device = "0,1,2,3"` divides the tilts among several GPUs and gives the same
series as one ([Several GPUs](performance.md#several-gpus)).
[Performance and memory](performance.md#tilt-series) gives the cost of
`pad_fft`, `interpolation` and specimen damage, and what the command holds in
memory.

## Beyond angles: real tilt geometry (quaternions and AreTomo3)

The tilt geometry fields describe a series of angles about a horizontal or
vertical axis. An
experimental acquisition has a tilt axis at an arbitrary angle and, after
alignment, a shift per tilt. `specter.tilt` (`read_aretomo3_aln`,
`read_aretomo3_xf`, `read_aretomo3_global_shifts`, `tilt_to_quaternions`)
parses the `.aln`, `.xf` and global-shift output of
[AreTomo3](https://github.com/czimaginginstitute/AreTomo3) (Peck et al.
2026), which runs AreTomo's tomographic alignment (Zheng et al. 2022), into
quaternions and translations. This geometry is available from Python only:
`Poses` takes arbitrary quaternions and shifts, as an alternative to
`Poses.tilt_series(angles)`, and the command does not expose them. Matching
the geometry of an experimental tilt series therefore uses
`Sample.tilt_series` directly:

```python
import torch
from specter.imaging import Exposure, Poses, Sample
from specter.tilt import read_aretomo3_aln

quaternions, shifts = read_aretomo3_aln("TS_001.aln", pixel_size=1.35)
poses = Poses(quaternions, shifts, ids=torch.arange(len(quaternions)))
exposure = Exposure.tilt_series(3.0, len(poses))
series = Sample.from_volume(volume, 1.35).tilt_series(
    poses, exposure, voltage=300.0, micrograph_size=512
)
```

The readers follow AreTomo3's own conventions, which were checked by
reconstructing a SPECTER-projected bead phantom with AreTomo3 (`-Cmd 2`)
from the same `.aln`. `ROT` is the tilt-axis angle measured
counter-clockwise from the image y axis, as in IMOD (Kremer et al.
1996), so `ROT = 0`
corresponds to `tilt_axis = "y"`. `TX`/`TY` are the shifts AreTomo3
applies to align a raw image, so the raw image holds its content displaced
by `+(TX, TY)`, and the returned translations are `-(TX, TY)` in Å.

## Using it from Python

`run_tilt_series(config)` (`specter.pipelines`) is the function the command
calls. It takes a `TiltSeriesConfig`, built directly or loaded with
`specter.config.load_config`. Quaternion-based tilt geometry and per-tilt CTF
variation, which the config does not expose, use `Sample.tilt_series` and
`TiltSeries` (`specter.imaging`) directly; `run_tilt_series` is a wrapper
around them. [Tilt series](../walkthrough/tilt-series.md) steps through the
same calls, and
[Composing a tilt series by hand](../tutorials/tilt-series-engines.md) through
the engines beneath them.

## See also

- [`configs/tiltseries.toml`](https://github.com/joelyeois/specter/tree/main/configs):
  the commented example config.
- [Build a tomogram specimen](build-tomogram.md): builds the volume this
  page images.
- [Performance and memory](performance.md): timing and memory.
- [Forward simulation](../concepts/forward-simulation.md),
  [Scattering](../concepts/scattering/index.md),
  [Aberrations](../concepts/aberrations.md),
  [Detector](../concepts/detector.md): the physics behind each stage.
- [Ice structure](../concepts/ice.md): the `ice_model` options.
- [Specimen deformation](../concepts/specimen-deformation.md): the
  `deformation_*` options.

## References

- Brilot, A. F., Chen, J. Z., Cheng, A., Pan, J., Harrison, S. C., Potter,
  C. S., Carragher, B., Henderson, R., & Grigorieff, N. (2012). Beam-induced
  motion of vitrified specimen on holey carbon film. *Journal of Structural
  Biology*, 177(3), 630–637.
  [doi:10.1016/j.jsb.2012.02.003](https://doi.org/10.1016/j.jsb.2012.02.003)
- Burt, A., Toader, B., Warshamanage, R., von Kügelgen, A., Pyle, E.,
  Zivanov, J., Kimanius, D., Bharat, T. A. M., & Scheres, S. H. W. (2024). An
  image processing pipeline for electron cryo-tomography in RELION-5. *FEBS
  Open Bio*, 14(11), 1788–1804.
  [doi:10.1002/2211-5463.13873](https://doi.org/10.1002/2211-5463.13873)
- Chan, H., Cherukara, M. J., Narayanan, B., Loeffler, T. D., Benmore, C.,
  Gray, S. K., & Sankaranarayanan, S. K. R. S. (2019). Machine learning
  coarse grained models for water. *Nature Communications*, 10(1), 379.
  [doi:10.1038/s41467-018-08222-6](https://doi.org/10.1038/s41467-018-08222-6)
- Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
  single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
  *eLife*, 4, e06980.
  [doi:10.7554/eLife.06980](https://doi.org/10.7554/eLife.06980)
- Hagen, W. J. H., Wan, W., & Briggs, J. A. G. (2017). Implementation of a
  cryo-electron tomography tilt-scheme optimized for high resolution
  subtomogram averaging. *Journal of Structural Biology*, 197(2), 191–198.
  [doi:10.1016/j.jsb.2016.06.007](https://doi.org/10.1016/j.jsb.2016.06.007)
- Kremer, J. R., Mastronarde, D. N., & McIntosh, J. R. (1996). Computer
  visualization of three-dimensional image data using IMOD. *Journal of
  Structural Biology*, 116(1), 71–76.
  [doi:10.1006/jsbi.1996.0013](https://doi.org/10.1006/jsbi.1996.0013)
- Naydenova, K., Jia, P., & Russo, C. J. (2020). Cryo-EM with sub–1 Å
  specimen movement. *Science*, 370(6513), 223–226.
  [doi:10.1126/science.abb7927](https://doi.org/10.1126/science.abb7927)
- Peck, A., Yu, Y., Paraan, M., Kimanius, D., Ermel, U. H., Hutchings, J.,
  et al. (2026). AreTomoLive: automated reconstruction of comprehensively
  corrected and denoised cryo-electron tomograms in real time and at high
  throughput. *Nature Methods*, 23(6), 1121–1125.
  [doi:10.1038/s41592-026-03093-y](https://doi.org/10.1038/s41592-026-03093-y)
  (Describes AreTomo3.)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach to
  cryo-EM structure determination. *Journal of Structural Biology*, 180(3),
  519–530. [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Zheng, S., Wolff, G., Greenan, G., Chen, Z., Faas, F. G. A., Bárcena, M.,
  Koster, A. J., Cheng, Y., & Agard, D. A. (2022). AreTomo: An integrated
  software package for automated marker-free, motion-corrected
  cryo-electron tomographic alignment and reconstruction. *Journal of
  Structural Biology: X*, 6, 100068.
  [doi:10.1016/j.yjsbx.2022.100068](https://doi.org/10.1016/j.yjsbx.2022.100068)
