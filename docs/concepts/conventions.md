# Conventions

This page collects the sign, unit, axis, and pose conventions that
`specter` follows. It serves two tasks: importing experimental
metadata into a simulation, and comparing `specter`'s output against
another package. A mismatched convention raises no error in either task:
a wrong sign or a wrong axis still produces a plausible image.

This page does not repeat definitions that belong to the file formats
themselves, such as the meaning of the Euler angles of RELION (Scheres
2012) or the layout of a STAR file; see
[RELION's conventions page](https://relion.readthedocs.io/en/release-3.1/Reference/Conventions.html).

!!! example "In code"
    This page is the theory behind [Scattering](../walkthrough/scattering.md) and [Contrast transfer function](../walkthrough/ctf.md#the-defocus-reference-plane), which show it step by step with code and figures.

!!! info "Source"
    `specter.constants`, `specter.fft`, `specter.rotations`,
    `specter.aberrations._functions`, `specter.scattering`,
    `specter.detectors`, `specter.io`.

## Units

Units are not internally uniform. They mirror the upstream file formats
each quantity comes from, which keeps `.cs` and `.star` values usable
without conversion at the boundary.

| Quantity | Unit |
|---|---|
| Lengths, pixel size, voxel size | Å |
| Defocus (`dfu`, `dfv`) | Å, positive = underfocus |
| Spherical aberration (`cs`) | Å |
| Astigmatism angle (`dfang`) | degrees |
| Phase shift (`phaseshift`), beam tilt (`tiltx`, `tilty`) | radians |
| Accelerating voltage | kV |
| Dose | e⁻/Å² per image |
| B-factor | Å² |
| Spatial frequency | 1/Å |
| Electrostatic potential | V |
| Tilt angles | degrees |

Angles are not uniform within a single `ctf_params` dict: `dfang` is in
degrees, while `phaseshift`, `tiltx`, and `tilty` are in radians. This matches [CryoSPARC](https://cryosparc.com/)
(Punjani et al. 2017):
its `.cs` files store `ctf/df_angle_rad` in radians, and `io/_cryosparc.py`
converts it to degrees on the way in.

A second, larger unit distinction separates the two CTF backends. The
legacy `ctf_params` dict uses the units above. The `torch_ctf` backend's
native `CTFParameters` type instead uses micrometres for defocus,
millimetres for \(C_s\), and rad Å\(^n\) for Zernike coefficients.
`LegacyAberrationAdapter` converts between them, so a caller passing a
`ctf_params` dict never sees the difference, but a caller constructing
`CTFParameters` directly must use the native units.

## Array layout

Volumes are `(B, Z, Y, X)` and images are `(B, Y, X)`. \(Z\) is the beam
direction, the second-to-last axis is \(y\) (rows), and the last axis is
\(x\) (columns). This is the same order the MRC format (Cheng et al. 2015)
uses on disk, so writing
volumes and image stacks needs no transposition.

## Canvas coordinates

Positions are in Å, relative to the centre of the volume they are placed in.
Voxel \(k\) of an axis of \(n\) voxels of size \(\Delta\) sits at
\((k - \lfloor n/2 \rfloor)\,\Delta\), so the origin lies exactly on voxel
\(\lfloor n/2 \rfloor\) whatever the parity of \(n\). This is the index the
default rotation origin and a centred spectrum's DC term also use. The faces
of the volume are at \(-(\lfloor n/2 \rfloor + \tfrac{1}{2})\,\Delta\) and
\((n - \lfloor n/2 \rfloor - \tfrac{1}{2})\,\Delta\), so an even axis is
centred half a voxel below the origin rather than on it.

Everything that places density into a volume records its position in this
frame and renders at that position:

- Rotated copies (crowding duplicates, micrograph particles, tomogram
  proteins, filament subunits, tubulin dimers and transmembrane proteins) are
  added at the nearest whole voxel, and the remainder, at most half a voxel
  per axis, is applied by the affine resample that rotates them
  (`rotations.fold_subvoxel_offsets`).
- Gold beads are built with the remainder already applied to their atoms and
  boundary (`BeadGenerator.generate(offset_xyz=...)`), since resampling a
  finished bead would blur its lattice.
- A membrane instance is merged into the volume a whole voxel at a time, so
  its position is snapped to the nearest voxel before its transmembrane
  proteins, labels or region masks use it. Its own working grids put the
  organelle's centre on their voxel \(\lfloor m/2 \rfloor\).
- The shape packer records the render voxel a footprint was tested at, and
  the sphere packer's walls are the faces of the volume.
- An `IceProfile` evaluates its thickness, mid-plane and window on the same
  grid, so a particle and the ice column it is placed in agree.

## Fourier conventions

**FFTs are unshifted by default.** `specter.fft`'s `fft2`/`ifft2`/`fft3`
and their inverses return native PyTorch ordering, with the zero
frequency at index 0, unless `shift=True` is passed. A mask, envelope,
or propagator built by the caller must use the same ordering. A
disk centred at index \(N/2\), the `fftshift` convention, multiplied into
an unshifted spectrum removes the zero frequency and retains the Nyquist
corners.

**Frequency grids are in 1/Å.** `specter` builds them from
`torch.fft.fftfreq(n, pixel_size)`, so the Nyquist frequency is
\(1/(2\,\Delta x)\) and no cycles-per-pixel conversion is involved.

**`specter` measures azimuth from \(+y\).** On the 2D frequency grid,
`KY` varies along axis 0 and `KX` along axis 1, and the azimuthal angle is
\(\theta = \operatorname{atan2}(k_x, k_y)\). This lets `dfang` from a
`.cs` or `.star` file work directly, with no 90° offset.

## Poses

Rotations are unit quaternions in the scalar-last \((x, y, z, w)\)
ordering of `roma` (Bregier 2021). Translations are in Å.

**A quaternion \(Q\) rotates the density by \(R(Q)^{-1}\).** A
feature at \(+x\), rotated by \(+90^\circ\) about \(z\), lands at \(-y\).
The volume path (`Specimen.scatter`'s `VolumeRotator`, which passes \(R\)
to `grid_sample`) and the coordinate path (`Specimen.from_atoms`, which
applies \(R^{\mathsf{T}}\) to atom positions) look like opposites in
source but produce the same
pose, because sampling a volume at \(R\mathbf{x}\) rotates its density by
\(R^{-1}\). This is the interpretation under which CryoSPARC rotation
vectors and RELION Euler angles map in without inversion.

**Translations follow RELION's origin-offset semantics.** `specter`
subtracts them rather than adding them: a translation of \((+10, 0)\) Å
moves a feature at \(x = +10\) Å to the box centre. The shift acts in the
image plane, *after* the rotation. This is the same frame RELION and
CryoSPARC define their origin offsets in: a phase ramp on an
already-extracted central slice, not a displacement of the 3D reference.

Expressing an image-plane shift as a single 3D affine requires
`build_affine_matrix` to pre-rotate the translation vector.
`grid_sample` samples the input volume at \(R\mathbf{x} + T'\), which
transforms the density by \(R^{-1}\) and then by \(-R^{-1}T'\). Setting
\(T' = RT\) makes the net displacement \(-T\) in the lab frame,
independent of the rotation. Applying \(T\) unrotated would instead shift
the particle in its own frame before the rotation. Because \(T\) always
carries a zero \(z\) component, translating the volume and translating
its projection are equivalent.

**The rotation origin is RELION's, not the geometric centre.** Volumes
rotate about index \([n_z/\!/2,\, n_y/\!/2,\, n_x/\!/2]\) by default
(`origin="relion"`). Passing `origin="center"` moves it to
\([(n_z-1)/2,\, (n_y-1)/2,\, (n_x-1)/2]\). The difference is half a voxel, which appears as a
systematic subpixel shift when comparing against a package that made the
other choice.

Conversion into `specter`'s representation:

| Source | Field | Conversion |
|---|---|---|
| CryoSPARC `.cs` | `alignments3D/pose` (rotation vector) | `roma.rotvec_to_unitquat` |
| CryoSPARC `.cs` | `alignments3D/shift` (px) | scaled to Å, `ctf/shift_A` subtracted |
| CryoSPARC `.cs` | `ctf/cs_mm` (mm) | × 10⁷ to Å |
| CryoSPARC `.cs` | `ctf/df_angle_rad` (radians) | to degrees |
| CryoSPARC `.cs` | `ctf/phase_shift_rad` (radians) | used as-is |
| CryoSPARC `.cs` | `ctf/tilt_A` (Å) | \(\arcsin(\text{tilt}/C_s)\), in radians |
| CryoSPARC `.cs` | `ctf/trefoil_A`, `ctf/tetra_A` (Å) | scaled by \(\lambda^2\) and \(\lambda^3\) to the phase coefficients `trefoil1`–`2`, `tetrafoil1`–`4` |
| CryoSPARC `.cs` | `ctf/anisomag` | read as the 2×2 magnification matrix and applied to the shifts |
| RELION `.star` | `rlnAngleRot/Tilt/Psi` (degrees) | `roma.euler_to_unitquat("ZYZ", degrees=True)` |
| RELION `.star` | `rlnOriginX/YAngst` | used as-is |
| RELION `.star` | `rlnOriginX/Y` (px), when the Å columns are absent | × pixel size |
| RELION `.star` | `rlnSphericalAberration` (mm) | × 10⁷ to Å |
| RELION `.star` | `rlnDefocusAngle` (degrees) | used as-is |
| RELION `.star` | `rlnPhaseShift` (degrees) | to radians |
| RELION `.star` | `rlnBeamTiltX/Y` (mrad) | × −10⁻³ to radians: the sign is opposite to CryoSPARC's |
| RELION `.star` | `rlnOddZernike`, `rlnEvenZernike` | expanded in powers of the frequency, as below |
| RELION `.star` | `rlnMagMat00`–`11` | read as the 2×2 magnification matrix and applied to the shifts |

### RELION's Zernike coefficients

CryoSPARC and SPECTER write each aberration as a single power of the frequency.
RELION writes them as coefficients of Zernike polynomials \(Z_n^m\), evaluated at the
frequency in 1/Å after the correction for anisotropic magnification (Zivanov et
al. 2020). The vectors are ordered

| Column | Order of \((n, m)\) |
|---|---|
| `rlnEvenZernike` | (0, 0), (2, −2), (2, 0), (2, 2), (4, −4), (4, −2), (4, 0), (4, 2), (4, 4) |
| `rlnOddZernike` | (1, −1), (1, 1), (3, −3), (3, −1), (3, 1), (3, 3) |

with \(\cos m\varphi\) for \(m \ge 0\) and \(\sin |m|\varphi\) for \(m < 0\). A polynomial also
holds the lower powers of its parity. For example
\(Z_4^2 = (4k^4 - 3k^2)\cos 2\varphi\) is a tetrafoil term and an astigmatism at once.
Every power is therefore read into the term it belongs to:

| Power | From the coefficients | SPECTER's term |
|---|---|---|
| \(k^0\) | \(c_{00} - c_{20} + c_{40}\) | subtracted from the phase shift |
| \(k^2\) | \(2c_{20} - 6c_{40}\) | subtracted from the mean defocus, over \(\pi\lambda\) |
| \(k^2 \cos 2\varphi,\ \sin 2\varphi\) | \(c_{2,\pm2} - 3c_{4,\pm2}\) | subtracted from the astigmatism, over \(\pi\lambda\) |
| \(k^4\) | \(6c_{40}\) | spherical aberration, over \(\pi\lambda^3/2\) |
| \(k^4 \cos 2\varphi,\ \sin 2\varphi\) | \(4c_{4,\pm2}\) | −`tetrafoil1`, `tetrafoil2` |
| \(k^4 \cos 4\varphi,\ \sin 4\varphi\) | \(c_{4,\pm4}\) | `tetrafoil3`, −`tetrafoil4` |
| \(k \cos \varphi,\ \sin \varphi\) | \(c_{1,\pm1} - 2c_{3,\pm1}\) | image shift, over \(2\pi\) |
| \(k^3 \cos \varphi,\ \sin \varphi\) | \(3c_{3,\pm1}\) | beam tilt, over \(2\pi\lambda^2 C_s\) |
| \(k^3 \cos 3\varphi,\ \sin 3\varphi\) | \(c_{3,\pm3}\) | `trefoil1`, `trefoil2` |

The signs of the fourth-order terms arise because SPECTER measures \(\varphi\) from the
y axis and RELION from the x axis.

RELION computes the phase of a beam tilt from the recorded \(C_s\), whatever
\(c_{40}\) adds to it, and SPECTER's beam tilt is rescaled accordingly. From version
3.1 RELION reads beam tilt, the Zernike vectors and the magnification matrix from
the optics block alone. In a file with that block, the same columns in the particles
block are ignored with a warning.

The reader and the writer were compared with images computed by RELION 5 itself for
the same files, with every coefficient alone and with all of them together. The
images agree to 0.6%, against 0.5% without aberrations, which is the difference
between the two programs' interpolation of the map.

## Applying a pose: real space or Fourier space

A pose is applied to a volume by one of four methods, selected by the
`rotate_mode` field of the `Propagation` settings group, passed as
`Specimen.scatter(..., rotate_mode=...)`, or as
`propagation=Propagation(rotate_mode=...)` to `Reconstructor` or
`Ghostbuster`. In a TOML config or on the command line it is the flat field
`rotate_mode` of `ParticleStackConfig` and `ReconstructionConfig`. All four
express the same convention and start from the same affine built above.
`"exact"`, `"real"` and `"fourier"` rotate the volume; `"exact"` does so
without interpolation (see
[Rotating through the transform](#rotating-through-the-transform)), while
`"real"` and `"fourier"` interpolate trilinearly and differ only in where.
`"surface"` never rotates the volume (see
[Sampling the Ewald surface](#sampling-the-ewald-surface)).

An unset `rotate_mode` is paired with the scattering model, in simulation
and reconstruction alike (`Propagation.rotation`), so that no pose is
interpolated. The single-scatter models (projection, first Born, Rytov and
the CTF model) take `"surface"`, since each is one sample of the volume's
transform. Multislice and the kinematic model need the posed volume and take
`"exact"`. One condition overrides the pairing: a simulated specimen
dressed with crowding, ice, damage, per-image atom rendering or an objective
aperture needs the posed volume, so it takes `"exact"` for every model, as
does `absorption_model="inelastic_mfp"`. Both modes carry gradients to the
rotation and the shift. A `rotate_mode` that is set is used as given.

`"real"` resamples the density with `grid_sample`, applying the
rotation and the translation together in one trilinear pass. `"fourier"`
transforms the volume, rotates the spectrum's real and imaginary parts, and
applies the translation as a phase ramp \(\exp(-2\pi i\,\mathbf{f}\cdot
\mathbf{d})\) before transforming back.

The translation is **exact** under `"fourier"`, sub-voxel shifts included,
since a phase ramp is not an interpolation. It is also **periodic**, as is
every Fourier-space method on this page (`"fourier"`, `"exact"`, `"surface"`
and the exact point-group average): density that a rotation or a shift
carries across a face of the box re-enters on the opposite face, where
`"real"` pads according to `padding_mode`.

The rotation is less accurate under `"fourier"` than under `"real"` away
from the box centre. The Fourier path interpolates the *spectrum* trilinearly, and an object far
from the box centre has a rapidly oscillating phase that linear
interpolation cannot follow, so its error grows with distance from the
centre while the real-space error stays flat. Measured against an
analytic ground truth, as a fraction of peak density:

| Distance from box centre | `"real"` | `"fourier"` |
|---|---|---|
| 1 voxel | 0.043 | 0.005 |
| 3 voxels | 0.035 | 0.011 |
| 6 voxels | 0.042 | 0.034 |
| 11 voxels | 0.045 | 0.096 |

`"fourier"` is therefore the more accurate choice for a compact particle
centred in a roomy box, and the less accurate one for a crowded or off-centre
specimen, or for any volume whose density reaches the box edge. It costs two
FFTs and two resampling passes rather than one.

Rotation origin follows the same `"relion"` / `"center"` choice described
above. In Fourier space, the rotation necessarily centres on the
spectrum's DC term, which `fft3(..., shift=True)` places at `n // 2`.
`"center"` is reached by folding the half-voxel offset into the same phase
ramp, for cubic volumes only. `"exact"` rotates about the RELION origin
only and raises for `origin="center"`.

The rotation of a tilt series is a separate setting: `TiltSeries` resamples
its volume with a cubic B-spline by default (`interpolation="cubic"`), with
`"linear"` as the alternative.

### Rotating through the transform

A rigid motion of a band-limited density is a rigid motion of its spectrum.
With the posed volume \(U(\mathbf{x}) = V(R(\mathbf{x} + \mathbf{t}))\),

\[
\hat U(\mathbf{q}) = \hat V(R\,\mathbf{q})\,
e^{2\pi i\,\mathbf{q}\cdot\mathbf{t}},
\]

where \(\hat V\) is the discrete-space Fourier transform of the volume about
its centre voxel. `rotate_mode="exact"`
(`specter.rotations.rotate_volume_exact`) evaluates \(\hat V\) at the rotated
half-spectrum frequencies with a type-2 non-uniform FFT (Barnett et al. 2019;
Shih et al. 2021), multiplies by the phase of the shift and of the move of the
origin from voxel \(n/2\) to voxel 0, and inverts with one real FFT. No step
resamples the grid. The spectrum is kept inside the Nyquist sphere,
\(|\mathbf{q}| < 1/2\) cycles per voxel, the band every orientation samples
in full; the corners of the cube beyond it are set to zero. The backward pass
is the adjoint, a type-1 transform of the incoming gradient, so the posed
volume is differentiable in the template. It is differentiable in the pose
too. Let \(\mathbf{w} = R\mathbf{q}\) and let \(\boldsymbol{\tau} =
R\,\mathbf{t}\) be the shift in the template's frame, so that
\(\mathbf{w}\cdot\boldsymbol{\tau} = \mathbf{q}\cdot\mathbf{t}\). The
spectrum \(\hat V(\mathbf{w})\,
e^{2\pi i\,\mathbf{w}\cdot\boldsymbol{\tau}}\) changes with \(\mathbf{w}\) by
\(\nabla\hat V(\mathbf{w}) + 2\pi i\,\boldsymbol{\tau}\,\hat V(\mathbf{w})\) times the
phase, and with the shift \(\boldsymbol{\tau}\) by \(2\pi i\,\mathbf{w}\) times the
spectrum. The components of \(\nabla\hat V\) are the transforms of the
volume weighted by its centred coordinates, so the backward evaluates
\(\hat V\) and its gradient in one more batched type-2 transform at the
points it already sets, and only when the pose requires a gradient.

The reference for a rotated template is the same atoms rendered at the pose
(`Specimen.from_atoms`). The renderer takes each voxel's average of the atomic
potential, so its output is the band-limited potential times a box aperture,
plus the content beyond Nyquist that the sampling folds back. The table scores
each method against the band-limited atomic potential (Peng factors per
element, evaluated exactly by a type-1 transform) times the same aperture,
over eight random poses of apoferritin (22FX, \(256^3\) at 0.78 Å), as the
ratio of the recovered to the true amplitude in a resolution shell:

| Shell | per-pose render | `"exact"` | `"real"` | `"fourier"` |
|---|---|---|---|---|
| 8 Å | 1.000 | 0.997 | 0.969 | 0.781 |
| 4 Å | 1.000 | 0.999 | 0.882 | 0.791 |
| 1.56 Å (Nyquist) | 1.000 | 1.003 | 0.431 | 0.792 |

The residual of the exactly rotated template equals that of the per-pose
render in every shell (0.020 at 8 Å, 0.042 at 4 Å, 0.64 at Nyquist): both
carry the renderer's folded content, at different orientations, and the
rotation adds nothing to it. Trilinear interpolation in real space attenuates
by an amount that grows with frequency and depends on the pose; in Fourier
space it attenuates every shell by about a fifth, by an amount that depends on
the object's distance from the box centre. 6BDF and 4HHB at 1 Å give the same
pattern (`"real"` 0.43 at Nyquist, `"exact"` 1.00). The same holds in images
formed by multislice and Rytov propagation, bare and in 500 Å of ice, at 100
and 300 kV.

The transform is periodic (see above). A template whose density stays inside the box's
inscribed sphere loses nothing. `rotate_volume_exact` bounds the fraction
that can cross (`specter.rotations.wrapped_fraction`) and warns when it
exceeds 1%; below that bound the exactly rotated template was measured closer
to the per-pose render than `"real"`, and above it a larger box is required.
A simulated template is therefore rotated as it is: a window would delete its
density instead of noise. A reconstruction's map is windowed instead, under
`"exact"` and `"surface"` alike, since its corners hold only what the fit puts
there and both modes carry them into the image (see the
[reconstruction guide](../user-guide/reconstruction.md#pose-application)).

Each call to the non-uniform FFT costs two parts: the spreading or
interpolation, which grows with the number of points, and the fast Fourier
transform, deconvolution and clearing of the oversampled grid, which does
not. The second part is repeated in every call, so on the GPU
`rotate_volume_exact` concatenates the points of as many poses as fit in an
eighth of the device's memory, at about 56 bytes per point, and transforms
them in one call. On an L40 at a \(300^3\) box the forward and backward passes
take 24.5 ms per pose at five poses per call, 19.9 ms at eight and 15.7 ms at
thirty-two. The oversampled grid is twice the box along each axis while one
plan's grid fits in a sixteenth of the device's memory, and 1.25 times
otherwise, which holds a quarter of the memory. At a \(432^3\) box the
factor 2 takes 61 ms per pose and 1.25 takes 69 ms; at \(512^3\) the order
reverses (129 against 122 ms). The forward is identical bit for bit at any grouping; the
backward's type-1 transform accumulates with atomic additions, so it varies
in the last bits from run to run at any grouping. On the CPU each pose is
transformed in its own call, which keeps a pose's result independent of the
batch it is computed in.

### Sampling the Ewald surface

For the single-scatter models the slice sum that forms the exit wave is the
volume's transform on a surface. With the propagator \(F_z\) from slice
\(z\) to the exit plane,

\[
\sum_z \mathcal{F}_2[V_z](\mathbf{k})\,F_z(\mathbf{k})
= e^{i\phi(\mathbf{k})}\,
\hat V\!\left(k_x,\,k_y,\,\mp\tfrac{\lambda}{2}|\mathbf{k}|^2\right),
\]

where \(\hat V\) is the volume's discrete-space Fourier transform, the sign
is the Ewald curvature sign, and \(\phi\) collects the propagation to the
exit plane and the phase origin. Rytov exponentiates the same sum and first
Born linearises it; projection and the CTF model sample the plane
\(k_z = 0\). A rotation of the specimen therefore rotates the sampling
surface instead of the density, and an in-plane shift multiplies the result
by a phase ramp. `rotate_mode="surface"`
(`specter.scattering.surface_slice_sum`) evaluates the transform of the
unrotated volume at the rotated points with a type-2 non-uniform FFT
(Barnett et al. 2019; Shih et al. 2021), and its adjoint supplies the
gradient, so no step resamples the grid. Only points inside the Nyquist
sphere, \(|\mathbf{q}| < 1/2\) cycles per voxel, are sampled, the band
`"exact"` keeps; the rest of the image's spectrum, the corners of its square
beyond Nyquist, is zero. Beyond the sphere a rotated point leaves the cube on
which the volume's transform is known, and the transform's value there is an
alias of the periodic spectrum that depends on the orientation, not a
property of the specimen. With the same band, `"surface"` and `"exact"` give
the same exit wave to rounding (intensity correlation above 0.9999 for an
atomic model rendered at 1 Å, at the identity and at a general pose).

The method has three limits. Multislice and the kinematic model are not one
sample of the transform and are refused. Crowding, ice, dose damage,
per-image atom rendering and an objective aperture act on the posed volume,
which this method never forms, so `Specimen.scatter` refuses them as well;
it serves the bare template that `Reconstructor` scatters. Content shifted
across the box edge wraps periodically.

The rotation and the shift are both differentiable. The spectrum at
frequency \(\mathbf{q}\) is \(\hat V(R\mathbf{q})\), so its change with the
rotation is \(\nabla\hat V(R\mathbf{q})\cdot(\mathrm{d}R\,\mathbf{q})\), and each
component of \(\nabla\hat V\) is the transform of the volume weighted by
one of its centred coordinates, \(-2\pi i\,x V\), evaluated at the same
points. The three are computed in one batched transform, only when the
rotations are refined. A Rytov training step at a 300-voxel box that refines
rotations takes 5.9 ms per particle on an L40, against 13.9 ms with
trilinear rotation and 3.6 ms with the map alone.

### Point-group averaging

Point-group averaging uses neither rotation method by default. `apply_symmetry`,
which `Reconstructor` calls once per epoch to enforce a point group, takes
`method="exact"` (`symmetrize_exact`): it evaluates the volume's
discrete-space transform at rotated frequencies with a type-2 non-uniform FFT
(Barnett et al. 2019; Shih et al. 2021) and inverts the mean. No step
resamples the grid, so averaging a map that already has the symmetry returns
it unchanged. Both interpolating methods attenuate it instead, and the loss
compounds over the epochs of a reconstruction. Measured on a 560³ capsid at
1.47 Å per voxel, as the fraction of its amplitude a symmetric map keeps after
one I1 average:

| Resolution band | `"exact"` | `"real"` | `"fourier"` |
|---|---|---|---|
| 200–20 Å | 1.000 | 0.998 | 0.718 |
| 20–8 Å | 1.000 | 0.955 | 0.717 |
| 8–4.5 Å | 1.000 | 0.837 | 0.720 |
| 4.5–3.5 Å | 1.000 | 0.719 | 0.722 |
| 3.5–2.94 Å | 0.981 | 0.598 | 0.711 |

The remainder in the last `"exact"` row is aliasing in the test map itself.
The `"fourier"` loss is flat because the capsid fills most of the box, the
regime in which the table above shows that path to be least accurate. The
exact average holds for a map that is band-limited and lies inside the box's
inscribed sphere.

## Optical sign conventions

The four signs that define the forward model:

\[
t(\mathbf{r}) = \exp\!\big(+i\sigma\,\Delta z\, V(\mathbf{r})\big),
\qquad
F(k) = \exp\!\big(-i\pi\lambda\,\Delta z\, k^2\big)
\]

\[
T(k) = \exp\!\big(-i\chi(k)\big),
\qquad
\chi(k) = \pi\lambda k^2\Big(\tfrac{1}{2}C_s\lambda^2k^2 - \Delta f\Big)
\]

for the slice transmission function, the Fresnel propagator, the transfer
function, and the wavefront aberration phase respectively. \(\sigma\) is
the energy-dependent interaction parameter from
`scattering.interaction_parameter`, in 1/(V·Å).

**Positive defocus is underfocus**, the standard cryo-EM convention:
RELION defines `rlnDefocusU` as positive for underfocus, and CTFFIND
(Rohou & Grigorieff 2015), Gctf (Zhang 2016), and CryoSPARC report the
same sense. In `specter` this produces the
expected phase contrast. At 300 kV with \(\Delta f = +1\) µm, a weak
positive potential appears dark, its first CTF zero falling at
\(0.070\) Å⁻¹ against the \(\sqrt{1/\lambda\Delta f} = 0.071\) Å⁻¹
predicted by the formula above. At \(\Delta f = -1\) µm the same feature
appears bright.

The **overall sign of \(\chi\) is not universal**. `specter` follows
the form of Kirkland (2010), with \(\chi\) as written above and a transfer function
\(\exp(-i\chi)\). The 3DEM convention of Heymann et al. (2005), which
Gctf follows, uses \(\gamma = -\chi\). The two describe identical physics with
mirrored bookkeeping, so an imported expression must be checked as a whole
rather than term by term.

Two further conventions belong to the propagation stage and appear where
they act: the Ewald sphere curvature sign (`ews_curvature_sign`) and
amplitude contrast (`alpha`), both under
[Scattering](scattering/index.md#two-conventions-shared-by-every-model).

## The defocus reference plane

A thick specimen has no single defocus: each plane at height \(z\) is imaged
at its own, and the defocus increases by one ångström for every ångström
towards the exit face, since an underfocused lens images a plane upstream of
the specimen. The defocus a CTF fit reports is that of the
specimen's centre of scattering mass, which Balakrishnan et al. (2023)
established and used to recover depth from a single shot. For a particle centred in its
box, or a uniform slab of ice, that is the box's midplane, and it is the value
a `.cs` or `.star` file records.

A propagating scattering model returns the wave where it leaves the volume,
at the exit face, half the box depth \(n_z\Delta x/2\) below the midplane,
where the defocus is larger by that much. `specter` therefore adds
\(n_z\Delta x/2\) to `dfu` and `dfv` before building a transfer function,
automatically (every `ExitWave` carries the shift as a `defocus_shift` of
\(-n_z\Delta x/2\), which `ExitWave.apply_ctf` subtracts), for every
propagating scattering model: `multislice`, `rytov`, `firstborn`, and
`kinematic`. The nominal defocus is then the midplane's, and is written to
a STAR or `.cs` file unchanged. The `projection` and `ctf` models have no
\(Z\) extent to offset from, so `specter` excludes them. A caller driving
`Scattering` and `Aberration` directly applies the shift with
`aberrations.defocus_midplane_shift`.

A scatterer at the midplane images exactly as the same scatterer with no
depth at the nominal defocus, while one at either face images as it would
\(n_z\Delta x/2\) off it;
`tests/test_aberrations_functions.py::test_nominal_defocus_is_the_midplane_defocus`
pins this. A tilt measures the shift over its own tilted column
(`imaging._tilt.tilt_defocus_shift`), and an ice profile adds the height of the
ice's thickness-weighted centroid above the midplane
(`IceProfile.centroid`), which is zero for any film whose mid-plane is level.

The correction uses the volume's geometric midplane, which equals the
centre of scattering mass only when scattering density distributes
uniformly along \(z\). This holds for the usual arrangement of a particle
centred in an ice-filled box. It does not hold for an axially asymmetric
specimen, such as a protein positioned near one face of a thick slab,
where the true reference plane sits at the scattering centroid instead.

## Potentials and intensities

Potential volumes are in **volts**. A box of water at the density of
amorphous ice, rendered with the default `bulk_scattering_factors =
"kirkland"`, returns a mean potential of 4.55-4.58 V at 0.5-1.5 Å voxels;
[Ice structure](ice.md) compares that value with the measured mean inner
potential of water. The scattering factors returned
by the `*_fourier` functions in `atom/_atomic_potentials.py` are in Å;
multiplying by \(c_1 = 2\pi a_0 e = 47.9\) V·Å² converts them to the
V·Å³ Fourier-space potential (Kirkland 2010); `PotentialBuilder` applies this factor.
Projected (2D) potentials are in V·Å.

Detector output is in **expected electron counts per pixel**,

\[
I = D \cdot \Delta x^2 \cdot \mathrm{DQE}(0) \cdot |\psi|^2
\]

with \(D\) the dose in e⁻/Å². `specter` applies shot noise as a Poisson
draw on these counts. It normalises the detector MTF as
\(\sqrt{\mathrm{DQE}(k)/\mathrm{DQE}(0)}\) so it acts as a pure blur, and
applies \(\mathrm{DQE}(0)\) separately as the counting efficiency above;
see [Detector](detector.md).

## Image polarity

The raw simulated intensity has **protein dark** at underfocus, as in an
experimental micrograph.

`specter` inverts saved particle stacks. With `normalize_particles`
enabled, the default for `specter simulate particles`, `specter` shifts
and scales each particle by the mean and standard deviation of its
background, the pixels outside the circle inscribed in the image, and then
negates it, so protein appears bright in the output `.mrcs`. This matches
the contrast-inverted particle stacks that RELION extraction and
CryoSPARC produce.

Reading works the other way round. A CryoSPARC stack records its polarity
in `blob/sign`: +1 for the recorded contrast, -1 for the inverted contrast
of a normalised restack. `specter match` and `Ghostbuster` bring every
image they read to the recorded polarity by multiplying it by its sign,
taken as -1 when the `.cs` file does not record one.

`specter` does not invert micrographs and tilt series.
`normalize_micrographs` and `normalize_tilt_series` both default to
disabled, and when enabled they standardise only. After any of these
normalisations the values are no longer electron counts.

## Files and output

`specter` writes results into per-artifact directories at the top of the
working directory (`particles`, `micrographs`, `tiltseries`, `tomograms`,
`ice`, `potentials`, `reconstructions`), resolved relative to the current working
directory. A run that opts into job tracking instead writes into a
numbered job directory, `[<project>/]<artifact>/J00N/`. The one
`output_dir` field controls both. See [Configure a run](../user-guide/configuration.md).

A `.specter` file marks the root of a project. `specter` creates it the
first time a tracked run needs one, and locates it by walking up from the
current directory the way `git` locates the nearest `.git`. Running from
a subdirectory continues that project's job numbering rather than
starting a second, disconnected sequence. When `SPECTER_JOBS_DIR` is set,
tracked runs are rooted there instead, whatever the current directory.

`specter` caches structures fetched by accession code outside the
project, at `$SPECTER_PDB_CACHE`, else `$XDG_CACHE_HOME/specter/pdb`,
else `~/.cache/specter/pdb`, following the convention `torch.hub` and
HuggingFace use for the same purpose. Every project therefore shares one
download. `specter` reads a structure supplied by path where it lies
and never copies it into the cache, which is what makes `specter cache
clean` safe: the cache holds only files that can be fetched again.

`specter` writes particle stacks, micrographs, and tilt series as float32
`.mrcs` paired with a `.star` file, and records the pixel size in both: in
the STAR file as `rlnImagePixelSize` and in the MRC header as `voxel_size`.
Tomogram volumes, which `specter build tomogram` writes, have no
accompanying STAR file and carry `voxel_size` in the MRC header alone.

Every MRC file `specter` writes follows one header convention:

- The axis order is the standard one (`mapc`, `mapr`, `maps` = 1, 2, 3), so
  the array on disk is `(Z, Y, X)` for a volume and `(N, Y, X)` for a stack.
- A stack of images is marked as one (space group 0, one section per cell)
  and a volume as a volume (space group 1). A `.mrcs` file is always a stack.
  A stack of a single image is the exception and is left unmarked, because
  the format cannot distinguish it from a lone 2-D image and readers would
  drop its leading axis.
- The voxel or pixel size is recorded in Å and is the same along every axis.
- The origin is zero. The frame of a file is its own box, whose centre is
  voxel \(\lfloor n/2 \rfloor\) on each axis (see
  [Canvas coordinates](#canvas-coordinates)). A potential map, a
  reconstruction of particles simulated from it, and a map that CryoSPARC or
  RELION wrote at the same box and voxel size therefore overlay in a viewer
  without a translation.

On reading, `specter` takes the array as stored and the voxel size from the
header. It ignores the origin, and warns when the header declares a
non-standard axis order, because the array is not transposed to correct it.
It also warns when the voxel sizes of a volume differ between axes: every
grid in `specter` has cubic voxels, so the x size is taken for all three
and such a file must be resampled first.

## Reproducibility

`specter.seed(n)` seeds Python's `random`, NumPy, and PyTorch on CPU and
on all CUDA devices, and so controls every random draw `specter` makes.
It does not make a run bit-reproducible. `torch.use_deterministic_algorithms`
is not enabled, since it costs performance, and two sources of
nondeterminism remain.

- **The forward model** varies at about \(2 \times 10^{-5}\) relative from
  run to run, through the order of GPU reductions and FFTs. Poisson
  sampling then discretises that variation: most pixels round to the same
  integer count, and the few that cross a rounding boundary differ by a
  whole draw. Two identical seeded runs of `specter simulate tiltseries`
  differ on about 0.1% of pixels, by up to 74 counts. With
  `noise_model = "none"` the same runs differ on almost every pixel, but
  only at about \(2 \times 10^{-5}\) relative.
- **`specter build tomogram`** renders its species in parallel and
  accumulates them in a nondeterministic order. Two seeded runs differ on
  about 29% of voxels, by about \(6 \times 10^{-6}\) V on a volume
  peaking near 24 V.

What a seed does guarantee is the specimen. On the CPU, which species are
placed, how many, and where are identical from run to run, and the labels,
picks and region volumes `specter build tomogram` writes are byte-identical.
On the GPU that holds for the cytosol but not for a membrane's contents:
membrane generation varies at about \(10^{-5}\) Å in the transmembrane
positions, which moves the lumen region by a few voxels, and the lumen
packing is sensitive to that change. Two GPU runs at one seed therefore
differ in their lumen and transmembrane picks and in a small fraction of
their protein and membrane label voxels.

A seeded particle stack is a function of the seed and the particle index,
not of how the stack was batched. `Specimen.scatter(seed=...)` and
`Image.detect(seed=...)` draw each particle's crowding, ice and detector
noise from a generator derived from the seed, the particle's index
(`Poses.ids`) and the stage (`random_seed.derive_seed`), so one batch of six
particles, two batches of three and several worker processes draw the same
stack. Under multislice the resulting images agree to float rounding. A
micrograph is seeded per index in the same way, and each tilt's noise per
seed, index and tilt. Without a `seed` argument every draw comes from the
global stream, and the batching decides which draw reaches which particle.

A comparison of two versions of the code at a fixed seed needs the same
version run twice as a control, since the differences above appear in that
comparison as well.

## References

- Balakrishnan, D., Chee, S. W., Baraissov, Z., Bosman, M., Mirsaidov, U.,
  & Loh, N. D. (2023). Single-shot, coherent, pop-out 3D metrology.
  *Communications Physics*, 6(1), 321.
  [doi:10.1038/s42005-023-01431-6](https://doi.org/10.1038/s42005-023-01431-6)
- Barnett, A. H., Magland, J., & af Klinteberg, L. (2019). A parallel
  nonuniform fast Fourier transform library based on an "exponential of
  semicircle" kernel. *SIAM Journal on Scientific Computing*, 41(5),
  C479–C504.
  [doi:10.1137/18M120885X](https://doi.org/10.1137/18M120885X)
- Bregier, R. (2021). Deep regression on manifolds: A 3D rotation case
  study. In *2021 International Conference on 3D Vision (3DV)* (pp.
  166–174). IEEE.
  [doi:10.1109/3DV53792.2021.00027](https://doi.org/10.1109/3DV53792.2021.00027)
- Cheng, A., Henderson, R., Mastronarde, D., Ludtke, S. J., Schoenmakers,
  R. H. M., Short, J., Marabini, R., Dallakyan, S., Agard, D., & Winn, M.
  (2015). MRC2014: Extensions to the MRC format header for electron
  cryo-microscopy and tomography. *Journal of Structural Biology*, 192(2),
  146–150.
  [doi:10.1016/j.jsb.2015.04.002](https://doi.org/10.1016/j.jsb.2015.04.002)
- Heymann, J. B., Chagoyen, M., & Belnap, D. M. (2005). Common conventions
  for interchange and archiving of three-dimensional electron microscopy
  information in structural biology. *Journal of Structural Biology*,
  151(2), 196–207.
  [doi:10.1016/j.jsb.2005.06.001](https://doi.org/10.1016/j.jsb.2005.06.001)
- Kirkland, E. J. (2010). *Advanced computing in electron microscopy* (2nd
  ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
- Punjani, A., Rubinstein, J. L., Fleet, D. J., & Brubaker, M. A. (2017).
  cryoSPARC: Algorithms for rapid unsupervised cryo-EM structure
  determination. *Nature Methods*, 14(3), 290–296.
  [doi:10.1038/nmeth.4169](https://doi.org/10.1038/nmeth.4169)
- Rohou, A., & Grigorieff, N. (2015). CTFFIND4: Fast and accurate defocus
  estimation from electron micrographs. *Journal of Structural Biology*,
  192(2), 216–221.
  [doi:10.1016/j.jsb.2015.08.008](https://doi.org/10.1016/j.jsb.2015.08.008)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach to
  cryo-EM structure determination. *Journal of Structural Biology*, 180(3),
  519–530.
  [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Shih, Y.-h., Wright, G., Andén, J., Blaschke, J., & Barnett, A. H. (2021).
  cuFINUFFT: A load-balanced GPU library for general-purpose nonuniform FFTs.
  In *2021 IEEE International Parallel and Distributed Processing Symposium
  Workshops (IPDPSW)* (pp. 688–697). IEEE.
  [doi:10.1109/IPDPSW52791.2021.00105](https://doi.org/10.1109/IPDPSW52791.2021.00105)
- Yesibolati, M. N., Laganà, S., Sun, H., Beleggia, M., Kathmann, S. M.,
  Kasama, T., & Mølhave, K. (2020). Mean inner potential of liquid water.
  *Physical Review Letters*, 124(6), 065502.
  [doi:10.1103/PhysRevLett.124.065502](https://doi.org/10.1103/PhysRevLett.124.065502)
- Zhang, K. (2016). Gctf: Real-time CTF determination and correction.
  *Journal of Structural Biology*, 193(1), 1–12.
  [doi:10.1016/j.jsb.2015.11.003](https://doi.org/10.1016/j.jsb.2015.11.003)
- Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of
  high-order aberrations and anisotropic magnification from cryo-EM data sets
  in *RELION*-3.1. *IUCrJ*, 7(2), 253–267.
  [doi:10.1107/S2052252520000081](https://doi.org/10.1107/S2052252520000081)
