# Pipeline overview

Every SPECTER forward simulator, whether it produces a single particle
image, a full micrograph, or a cryo-ET tilt series, runs the same ordered
sequence of stages on a 3D potential volume. The three differ only in
what builds that volume and how many times the chain repeats per run.
This page lays out the sequence once; each stage has its own page with
the underlying math.

!!! example "In code"
    This page is the theory behind [the walkthrough](../walkthrough/index.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.imaging` defines the chain as data objects and the verbs
    between them. A `Specimen` (one particle box), a `Sample` (a
    micrograph's field of view) and a `TiltSeries` each build the volume
    and scatter it into an `ExitWave`; `ExitWave.apply_ctf`,
    `ExitWave.intensity` and `Image.detect` complete the chain. The stages
    themselves are plain functions in `specter.imaging._stages`, which all
    three objects and both reconstructors call.

## The chain

1. **Potential.** A 3D electrostatic potential volume \(V(x,y,z)\) either
   arrives pre-built (`Specimen(potential, voxel_size)`,
   `Sample.from_volume`), is rendered once from a structure by
   `PotentialBuilder` (`Structure.render`), or is rebuilt from atomic
   coordinates for every image (`Specimen.from_atoms`). See
   [Specimens](specimens.md) and [Atomic potentials](atomic-potentials.md).
2. **Pose.** SPECTER rotates and translates the volume (or, equivalently,
   the atomic coordinates before voxelization) per simulation instance.
   See [Pose & crowding](pose-crowding.md) for the representation and
   [Conventions](conventions.md#poses) for the sign and origin
   conventions.
3. **Crowding** *(optional)*. SPECTER Poisson-disk places
   rigid-transformed duplicates of the same volume around the primary
   instance and sums them in, before ice. See
   [Pose & crowding](pose-crowding.md#crowding).
4. **Absorption field** *(optional)*. Under
   `absorption_model="inelastic_mfp"` with a specimen mean free path,
   SPECTER reads the imaginary potential off the specimen before any ice is
   added, since the material fraction of a voxel is only defined while the
   volume holds the specimen alone. Without a specimen mean free path the
   absorption is uniform, and `Scattering` applies it as a scalar instead
   of a field. See
   [Scattering](scattering/index.md#mean-free-path-absorption-support).
5. **Specimen radiation damage** *(optional)*. Under
   `dose_envelope_target="specimen"`, SPECTER applies the dose envelope to
   the specimen's 3D potential, crowding neighbours included, before the
   ice is added. In a particle stack the occupancy that weights the ice
   takes the same envelope. See [Aberrations](aberrations.md#envelopes).
6. **Ice (solvation)** *(optional)*. SPECTER adds an amorphous ice
   volume, weighting it in each voxel by the fraction that the specimen
   leaves free: \(1 - \mathrm{clamp}(\bar V / 7.0\,\mathrm{V}, 0, 1)\),
   where \(\bar V\) is the specimen potential coarse-grained by a 2 Å
   Gaussian and 7.0 V is the mean inner potential of protein. Under
   `Ice(motion_variance=...)` the ice fluctuation is first filtered to what
   survives the summed exposure, with its mean kept. See
   [Ice structure](ice.md).
7. **Objective aperture** *(optional)*. When `objective_aperture` is set,
   the potential is low-passed at the aperture's cut-off, since the
   scattering beyond it is charged as absorption rather than propagated.
   This has no effect at 1 Å/px and coarser.
8. **Scattering.** `Scattering` propagates the electron wave through the
   finished volume to a complex exit wave \(\psi(x,y)\). See
   [Scattering](scattering/index.md).
9. **Aberrations.** `Aberration` applies the microscope's transfer
    function (defocus, spherical aberration, astigmatism, and
    coherence/dose envelopes) to the exit wave, through
    `ExitWave.apply_ctf`. An exit wave turned into an intensity without it
    skips this stage. See [Aberrations](aberrations.md).
10. **Detector.** `Detector` turns the aberrated wave into expected
    electron counts per pixel, modelling MTF, DQE(0), shot noise, and (for
    direct electron detectors) coincidence loss. See
    [Detector](detector.md).

Stages 8 through 10 are [forward simulation](forward-simulation.md)
proper; stages 1 through 7 assemble the volume that forward
simulation runs on. The split also marks where the
single-particle and cryo-ET pipelines diverge: they build \(V\)
differently but hand it to the same downstream chain.

## How the objects use it

- **`Specimen.from_atoms`** rebuilds \(V\) from atomic coordinates on
  every `scatter` call: it rotates the coordinates, then `PotentialBuilder`
  voxelizes them. This is the more expensive path per image, and the one
  that keeps gradients with respect to the atomic coordinates.
- **`Specimen`** with a pre-built volume poses the *volume* itself for
  each image, without interpolation by default: a single-scatter model
  samples the volume's transform on the posed Ewald surface
  (`rotate_mode="surface"`), and multislice, or any model on a specimen
  dressed with crowding, ice or damage, rotates the volume through its
  transform (`"exact"`). Trilinear interpolation (`"real"`, `"fourier"`)
  is available on request; see
  [Conventions](conventions.md#applying-a-pose-real-space-or-fourier-space).
  It is cheaper per image than the coordinate path, at the cost of losing
  per-atom gradients. `Specimen.crowd`, `Specimen.damage` and
  `Specimen.solvate` record stages 3, 5 and 6, which `scatter` applies to
  every image in the fixed order above.
- **`Field`** describes a whole field of view rather than one box.
  `Field.pack` places duplicates of one template across the micrograph
  with the same crowding machinery (plus a `Packing` collision backend),
  `Field.solvate` adds its ice, and `Field.draw` assembles a new specimen
  for each micrograph as a `Sample`. `Sample.from_volume` takes a pre-built
  volume instead. `Sample.scatter` runs `IterativeScattering` slice by
  slice over the whole assembled volume. `Field.scatter` gives the same exit
  wave without assembling the volume: each z-slab is built on the device
  and propagated as soon as it is complete.
- **`TiltSeries`**, prepared by `Sample.tilt_series`, runs the same
  scattering, aberration and detector chain once per tilt angle, using
  `IterativeScattering` to resample Z-slices from the volume under each
  tilt's affine pose rather than materializing a full rotated copy per
  angle (see
  [Scattering](scattering/index.md#scattering-vs-iterativescattering)).
  Dose accumulates across tilts; the per-tilt physics is otherwise
  unchanged from a single particle image.

## The same chain runs in reverse

`Reconstructor` and `TomogramReconstructor` optimize a volume by running
the scattering and aberration stages of this chain on a candidate volume
and comparing the result against observed images. `Reconstructor` can also
refine pose, translation and defocus; `TomogramReconstructor` refines the
volume only, since its tilt poses are fixed. Both use the same scattering
and transfer-function code as the simulators, so a change to either
stage's physics reaches both directions.

The inverse does not run the whole chain. It accepts only the `Propagation`
and `Optics` settings groups. `Envelopes` and `Camera` are absent on
purpose: an experimental dataset gives no way to determine them, and the
high-frequency loss they describe is absorbed into the reconstructed
volume, so assuming values for them would add information the data do not
contain. Both reconstructors also reject `absorption_model="inelastic_mfp"`.
See [Reconstruct a volume](../user-guide/reconstruction.md).
