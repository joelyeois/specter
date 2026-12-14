# Atomic potentials

Every SPECTER simulation starts from the electrostatic potential of the
atoms in the structure. `PotentialBuilder` places a potential kernel, per
element or per bonded species, at every atom's coordinates to build
the 3D volume that `Scattering` then propagates the electron wave through.
This page gives the source and the mathematics of the three
parameterizations (Kirkland, Lobato, Shtyrov) and compares the Kirkland
kernels with the worked examples in Kirkland's *Advanced Computing in Electron Microscopy*
(Kirkland 2010).

!!! example "In code"
    This page is the theory behind [Structures and potentials](../walkthrough/potentials.md), which shows it step by step with code and figures.

!!! info "Source"
    Walks through `specter.atom` and
    `specter.potential`. Figures are produced by
    `docs-figures/atomic_potentials.py`, which calls the same public
    functions as the real code path.

## Parameterizing an atom's scattering factor

An isolated atom's electron scattering factor \(f_e(k)\) (a function of
spatial frequency \(k\), Å⁻¹) comes from relativistic Hartree-Fock
calculations as a numerical table, not a closed form. To use it inside
a differentiable simulator, SPECTER relies on published analytic fits that
express \(f_e(k)\) as a small sum of terms with known inverse Fourier
transforms. The same handful of fitted coefficients therefore gives both
the Fourier-space transfer factor and a real-space potential kernel, for
every element up to Z=103. The three parameterizations below differ only in
which elementary functions they sum:

| Parameterization | Fourier-space term | Real-space term |
|---|---|---|
| Kirkland | Lorentzian \(a/(k^2+b)\) **and** Gaussian \(c\,e^{-dk^2}\) | screened Coulomb (Yukawa) **and** Gaussian |
| Lobato | rational \(a(2+bk^2)/(1+bk^2)^2\) | screened Coulomb (Yukawa) **and** exponential |
| Shtyrov / Peng | Gaussian \(a\,e^{-bk^2/4}\) only | Gaussian only |

## Kirkland: Lorentzian + Gaussian sum

Kirkland's (2010) fit (`load_kirkland_parameters`, `kirkland_atomic_potential_*`)
uses three Lorentzian terms plus three Gaussian terms in Fourier space:
12 parameters \((a_i, b_i, c_i, d_i)\) per element.

\[
f_e(k) = \sum_{i=1}^{3} \frac{a_i}{k^2 + b_i} \;+\; \sum_{i=1}^{3} c_i\, e^{-d_i k^2}
\]

(`kirkland_atomic_potential_3d_fourier`; Kirkland 2010, Eq. C.15.) Each
Lorentzian term is a [Lorentzian
lineshape](https://en.wikipedia.org/wiki/Cauchy_distribution) in \(|k|\);
its inverse Fourier transform is a screened Coulomb or [Yukawa
potential](https://en.wikipedia.org/wiki/Yukawa_potential), the
\(a/r\cdot e^{-r}\) form that dominates close to the nucleus. The Gaussian
terms transform to Gaussians and contribute a smoother correction. Inverse-transforming term by term
gives the real-space potential (`kirkland_atomic_potential_3d`; Kirkland
2010, Eq. C.19):

\[
V(r) = 2\pi^2 a_0 e \sum_{i=1}^{3} \frac{a_i}{r}\, e^{-2\pi r \sqrt{b_i}}
     \;+\; 2\pi^{5/2} a_0 e \sum_{i=1}^{3} \frac{c_i}{d_i^{3/2}}\, e^{-\pi^2 r^2 / d_i}
\]

with \(a_0 = 0.529\) Å (Bohr radius) and \(e = 14.4\) V·Å (Kirkland's
electron-charge unit, chosen so that \(V(r)\) is in volts). The
2D projected form (`kirkland_atomic_potential_2d`), which
`PotentialBuilder.forward(method="2d")` renders, replaces the Lorentzian terms' real-space
partner with the modified Bessel function \(K_0\) (the 2D projection of a
3D Yukawa potential):

\[
V_{\mathrm{2D}}(r) = 4\pi^2 a_0 e \sum_{i=1}^{3} a_i\, K_0\!\big(2\pi r \sqrt{b_i}\big)
     \;+\; 2\pi^2 a_0 e \sum_{i=1}^{3} \frac{c_i}{d_i}\, e^{-\pi^2 r^2 / d_i}
\]

The figure below decomposes gold's (Z=79) fitted potential into its
individual Lorentzian and Gaussian terms. The Lorentzian terms dominate:
their coefficients run one to two orders of magnitude larger than the
Gaussians', and they carry the near-singular behavior close to \(r=0\),
as expected of a nucleus that is a point charge at this scale. The Gaussian
terms are a small, smooth correction across the whole range.

![Kirkland's fit for gold, decomposed into its 3 Lorentzian and 3 Gaussian terms.](../assets/images/atomic-potential-lorentzian-gaussian-terms-kirkland.png){ width="700" }
///caption
Kirkland's fit for gold, decomposed into its 3 Lorentzian and 3 Gaussian terms.
///

## Lobato: a rational Fourier form

Lobato & Van Dyck (2014) fit five terms of a different rational form,
enforcing physical constraints (correct behavior as \(k\to0\) and at large
angle) more tightly than Kirkland's Lorentzian+Gaussian sum:

\[
f_e(k) = \sum_{i=1}^{5} a_i\, \frac{2 + b_i k^2}{(1 + b_i k^2)^2}
\]

(`lobato_atomic_potential_3d_fourier`; Lobato & Van Dyck 2014, Eq. 56.) Each rational term
inverts to an elementary real-space function, a screened Coulomb term
\(e^{-2\pi r/\sqrt{b_i}}/r\) plus a bare exponential
(`lobato_atomic_potential_3d`):

\[
V(r) = \frac{\pi^2}{\kappa} \sum_{i=1}^{5} \frac{a_i}{b_i^{3/2}}
       \left(\frac{\sqrt{b_i}}{\pi r} + 1\right) e^{-2\pi r/\sqrt{b_i}},
\qquad \kappa = \frac{1}{2\pi a_0 e}
\]

The modified Bessel functions \(K_0\) and \(K_1\) enter only the
projected, two-dimensional potential (`lobato_atomic_potential_2d`), where
the integral of these terms along the beam direction produces them.

`ice/_kernels.py` and `PotentialBuilder` accept Kirkland and Lobato
interchangeably as element-indexed parameterizations. For carbon the two
agree to within 0.1% (see the comparison figure
[below](#shtyrov-bonded-species-gaussian-sum)).

## Shtyrov: bonded-species Gaussian sum

Kirkland and Lobato both fit *bare, unbonded* elements, computed ab initio
from relativistic Hartree-Fock atomic structure. At cryo-EM resolutions,
most atoms sit in covalent or hydrogen-bonded environments (the oxygen in
a water molecule, a carbon in a peptide backbone) whose local electron
density differs measurably from an isolated atom's. Shtyrov et al. (2026)
infer scattering factors by Bayesian estimation from high-resolution
cryo-EM electrostatic-potential maps (catalase reconstructions and a
broader public training set), then fit a five-term Gaussian sum per *bonded species descriptor* (e.g.
`"O(HH)"`, `"C(HHHC)"`, as produced by `PDB.get_atom_species`) rather than
per element, as implemented by their [`sffit`](https://github.com/as2875/sffit)
tool:

\[
f_e(k) = \sum_{i=1}^{5} a_i\, e^{-b_i k^2 / 4}
\]

Being a pure Gaussian sum, both directions are elementary
(`shtyrov_atomic_potential_3d_fourier_by_species` /
`shtyrov_atomic_potential_3d_by_species`):

\[
V(r) = 2\pi e\, a_0 \sum_{i=1}^{5} a_i \left(\frac{4\pi}{b_i}\right)^{3/2} e^{-4\pi^2 r^2 / b_i}
\]

Atoms whose bonded species is not in the bundled table fall back to
`peng_atomic_potential_3d`, the per-element independent-atom scattering
factors (Peng et al. 1996) built into [gemmi](https://gemmi.readthedocs.io/)
(Wojdyr 2022). SPECTER evaluates it with the same
closed form, in the same units, so it adds to matched-species Shtyrov
kernels in one potential volume. `PotentialBuilder` and
`TomogramSpecimenGenerator` default to `parameterization="shtyrov"`.
`MicrographSpecimenGenerator` takes a template that is already rendered and
has no parameterization of its own.

A builder that is given no species has nothing to match. `Specimen.from_atoms`
renders bare coordinates, which carry no bonds, so under the default every
atom takes its element's Peng factors.

The frequency of the fallback depends on hydrogen. Twenty of the forty-two
tabulated species name a hydrogen neighbour, and a species descriptor is built
from the atoms present in the model, so a methyl carbon in a
structure without hydrogens is described as `C(C)` rather than `C(HHHC)` and
matches nothing. Deposited structures rarely carry hydrogens, and supplying
them requires a Monomer Library (Vagin et al. 2004; see
[Installation](../installation.md#monomer-library-for-shtyrov-scattering-factors)).
Without one, around 44% of a protein's atoms fall back to Peng, measured on
myoglobin (PDB 1A6M; Vojtěchovský et al. 1999), where coverage rises from 56% to 99% once a library is available.
The atoms that still resolve are those whose neighbours are all heavy:
carbonyl and carboxyl carbons and oxygens, aromatic ring junctions, proline's
nitrogen, disulfides, and the nucleic-acid phosphate backbone.

![Kirkland, Lobato, and Peng's independent-atom-model potentials for carbon, overlaid.](../assets/images/atomic-potential-parameterization-comparison.png){ width="600" }
///caption
Kirkland, Lobato, and Peng's independent-atom-model potentials for carbon, overlaid.
///

Kirkland and Lobato, both fit directly to the same tabulated bare-carbon
scattering factors, agree to within 0.1% everywhere in this plot. Peng's
independently-fit model tracks both closely for \(r \gtrsim 0.05\) Å (within
a few %, overshooting by ~15-20% around \(r\approx0.08\)-0.1 Å), but
undershoots by more than 2x at \(r = 0.02\) Å, a radius below the range
that a bonding environment affects. Peng serves only as the per-element
fallback for bonded species missing from the Shtyrov table.

### Hydrogen coordinates

A species descriptor is built from the bond graph, not from coordinates, so
the fitted factors apply whichever positions a hydrogen occupies.
`readd_hydrogens` only controls whether SPECTER adds hydrogen *density*,
and whether it comes from ideal or deposited geometry.

The default, `"auto"`, follows the file: hydrogens a structure already carries
stay exactly where they are, and SPECTER adds hydrogens only to a structure
that has none, since deposited positions are data and ideal geometry would
replace them with a model.

| | atoms | H | typed |
|---|---:|---:|---:|
| **1A6M**: no deposited H, no library | 1,445 | 0 | 56% |
| 1A6M: `"auto"` (adds them) | 2,668 | 1,223 | 99.6% |
| **7a4m** (Nakane et al. 2020): deposited H, `"auto"` (keeps them) | 2,862 | 1,341 | 99.4% |
| 7a4m: `readd_hydrogens=True` (replaces them) | 2,848 | 1,327 | 99.9% |

The two explicit settings remain available:

```python
PDB("7a4m", compute_atom_species=True, readd_hydrogens=True)   # ideal geometry
PDB("1a6m", compute_atom_species=True, readd_hydrogens=False)  # add none
```

`True` always re-adds from ideal geometry, the configuration the factors were
fitted in. `False` never re-adds: hydrogens the file lacks become
zero-occupancy atoms that inform their neighbours' species without being
rendered, which on 1A6M lifts typing from 56% to 99.2% while leaving the atom
set untouched at 1,445.

A partially hydrogenated structure counts as carrying them, so `"auto"` keeps
the hydrogens present rather than replacing them; `True` completes it.

## Which parameterization applies to what

Shtyrov is fitted for biomolecules, and its tabulated species run over
0.011–0.62 Å⁻¹. A mean inner potential is a k=0 quantity, so evaluating one
from those fits extrapolates below the data they were fitted to. This is
visible in the tables themselves: `H(C)`'s tabulated values are negative
across the low-frequency end and cross zero near 0.2 Å⁻¹.

SPECTER therefore parameterizes bulk materials separately from biomolecules,
under two configuration fields:

| Field | Governs | Default |
|---|---|---|
| `scattering_factors` | Anything with bond topology: targets, filler, filaments, microtubules, transmembrane proteins | `shtyrov` |
| `bulk_scattering_factors` | Ice, the carbon film, gold fiducials | `kirkland` |

Electron holography supports the split. For amorphous ice, Kirkland lies
closer to the measured mean inner potential than the Shtyrov water species
does; [Ice structure](ice.md#rendering) gives the
values. For amorphous carbon, Kirkland, Lobato and Peng
agree with each other to 0.5%, while the `C(CCC)` proxy sits around 40% above
all three per unit density against a measured 5.19 V per g/cm³ (Wanner et
al. 2006).

A membrane's bilayer follows `scattering_factors`, but it is built from bare
lipid coordinates with no bond topology. Under `shtyrov` every lipid atom
therefore takes the Peng fallback described above, and under `kirkland` or
`lobato` it takes those per-element factors.

## From a single atom to a potential volume

The formulas above give one atom's potential on a continuous radial
coordinate. `PotentialBuilder` turns a full structure's coordinates into a
voxel grid in one of three ways:

- **Supersample-then-pool** (`compute_supersampling_parameters`,
  `method="3d"`): `PotentialBuilder` samples
  each element's kernel on a finely-spaced grid (0.1 Å by default, fine
  enough to resolve the near-\(r=0\) peak), then average-pools it down to
  the main volume's voxel size. It splats atom positions onto the main
  grid with `soft_voxelize_coordinates` (trilinear, differentiable) and
  FFT-convolves them with the pooled kernel, once per unique element.
  The grid parities of this path are fixed; see
  [below](#supersampling-then-pooling).
- **Analytic scatter-add** (`method="analytic"`, the default for every
  parameterization): `PotentialBuilder` averages each atom's terms over
  every voxel they overlap in a small local window, then scatter-adds the
  result into the volume. Gaussian terms are integrated over the voxel in
  closed form with `erf`, which is exact. The screened-Coulomb terms of
  Kirkland and Lobato have a \(1/r\) singularity and no such closed form, so
  they are averaged over the sphere of the voxel's volume
  (`yukawa_shell_average`), an approximation with a typical relative error
  of 2-3% per term and a worst case near 20%. The path needs no FFT and no
  precomputed kernel. It dispatches on `parameterization` to
  `build_potential_volume_analytic_scatter_kirkland`/`_lobato`, or, for
  Shtyrov, to `build_potential_volume_analytic_scatter` on each atom's
  per-bonded-species coefficients, with per-element Peng where a species
  does not resolve. It is differentiable with respect to atom coordinates.
  It does not implement `periodic=True`, for which `method="3d"` is
  required.
- **Projected kernels** (`method="2d"`): each element's projected potential
  is placed in the plane, without a depth axis. It is not available with
  species-grouped Shtyrov potentials or with `periodic=True`.

### Supersampling then pooling

`compute_supersampling_parameters` constrains the parity of both grids.

- **The fine grid is even.** Under the symmetric sampling convention an
  even grid has no sample at \(r = 0\), where the Kirkland and Lobato
  potentials diverge as \(1/r\). Every pooled voxel is then a finite
  average of fine samples, the nearest lying \(\sqrt{3}/2\) fine steps
  from the origin.
- **The pooled kernel is odd.** An odd kernel has a centre voxel, and when
  the fine grid is even that voxel is centred exactly on \(r = 0\). An
  even kernel has no centre voxel; its origin lies between two voxels, and
  every potential built by convolving with it is displaced half a voxel
  from the coordinates it was built from.
- **The supersampling factor is even.** An even fine grid that pools to an
  odd kernel needs an even factor, so an odd factor (from rounding
  `dx / dx_atom`) is doubled. Below 0.1 Å per voxel the factor is 2.

Without these rules the pooled size would follow from the fine-grid
rounding and come out even for 20 of the 36 pixel sizes between 0.5 and
4.0 Å (for example \(8^3\) at 0.731 Å and \(4^3\) at 1.5 Å). The same
kernels render ice, where the half-voxel offset combined with a linear
convolution would leave the canvas faces at reduced potential; see
[Ice structure](ice.md#rendering).

The two 3D methods render the voxel average of the potential rather than a
point sample at the nearest grid point; the average is exact for Gaussian
terms and approximate as described above for screened-Coulomb terms. The
potential peaks sharply at the atom centre, so a point sample would depend
strongly on the atom's sub-voxel position.

The analytic path also needs a cutoff radius `rcut` beyond which SPECTER
treats an atom's contribution as negligible. Left unset, `PotentialBuilder`
picks one automatically via `recommended_rcut`: a per-element (or, for
Shtyrov, per-bonded-species) lookup table of the minimum radius that
captures at least 99.5% of an atom's integrated potential, maximized over
every element or species present in the structure. Light-element
structures (H, C, N, O) need only ~2-2.5 Å; heavier or more diffuse
elements such as K or Na need ~5 Å.

## Debye-Waller damping from deposited B-factors

Every formula above describes a static atom. A structure file also carries
an isotropic B-factor per atom, and `PotentialBuilder(b_factors=...)`
applies it. In Fourier space a Debye-Waller factor multiplies an atom's
scattering amplitude by \(\exp(-Bk^2/4)\), which for a sum of Gaussians is a
widening of each term, \(b_i \rightarrow b_i + B\). The closed form is
therefore unchanged and the damping adds no cost.

Damping is off by default; the `use_deposited_bfactors` config field enables
it. Two properties govern its use.

The first is that it duplicates an imaging term unless it varies per atom.
`Aberration(bfactor=...)` multiplies the whole transfer function by the same
\(\exp(-Bk^2/4)\), so a single B applied to every atom is the envelope
SPECTER already provides, and applying both counts the same damping twice.
What no envelope can express is spatial variation: a flexible loop damped
more than a rigid core. That is the case a per-atom column covers.

The second is that a deposited B-factor is not a measured mean-square
displacement. It absorbs real disorder, model error and refinement
convention together, and cryo-EM entries are frequently deposited with a
constant or zero column. Rendering a structure's own column makes the
specimen depend on how that structure was refined, which is why the
default renders the static model.

The two other backends refuse a `b_factors` argument rather than dropping
it. Kirkland's and Lobato's parameterizations carry Lorentzian terms, whose
convolution with a Gaussian is a Voigt profile with no closed form to
voxel-average. The `"2d"` and `"3d"` methods convolve one precomputed
kernel per element group, which admits no per-atom width. `recommended_rcut` widens its tabled radius by \(3\sqrt{B/8\pi^2}\),
the 3-sigma width of the B-factor's own Gaussian, since the tables were
derived for static atoms and the damped tail reaches further.

## Worked example: reproducing Kirkland's textbook figures

SPECTER validates the atomic potential and imaging code against the
worked examples in Kirkland (2010, Ch. 5), using the standard five-element test
row (C, Si, Cu, Au, U). `docs-figures/atomic_potentials.py` runs the four
steps, and [Single atoms in bright field](../tutorials/single-atoms.md) gives
the code of steps 3 and 4 as one block to copy:

1. **3D atomic potential vs. radius** (Kirkland Fig. 5.4):
   `kirkland_atomic_potential_3d` evaluated on a radial grid.
2. **2D projected potential vs. radius** (Kirkland Fig. 5.5):
   `kirkland_atomic_potential_2d`.
3. **Transmission function** \(t(x,y) = e^{i\sigma V_{\mathrm{2D}}(x,y)}\)
   for all five atoms placed in a row (Kirkland Fig. 5.11), where
   \(\sigma\) is the interaction parameter at 200 kV.
4. **Coherent bright-field phase-contrast image** (Kirkland Fig. 5.12): the
   transmission function propagated through a Scherzer-condition (Scherzer
   1949) CTF (\(C_s=1.3\) mm, \(\Delta f=700\) Å, 10.37 mrad aperture), and its line
   scan through the atom centers (Kirkland Fig. 5.13).

Each figure below places SPECTER's own output beside a scan of the
corresponding textbook figure, at a matching size, for direct visual
comparison.

![SPECTER's 3D atomic potential against radius, per element, compared against Kirkland's Fig. 5.4.](../assets/images/atomic-potential-3d-kirkland.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
SPECTER's 3D atomic potential against radius, per element, compared against Kirkland's Fig. 5.4.
///

The same potentials projected to 2D:

![SPECTER's 2D projected atomic potential against radius, per element, compared against Kirkland's Fig. 5.5.](../assets/images/projected-atomic-potential-2d-kirkland.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
SPECTER's 2D projected atomic potential against radius, per element, compared against Kirkland's Fig. 5.5.
///

The transmission function's real part shows the expected near-\(1.0\)
background with a sharp dip at each atom center, deepening with atomic
number; the imaginary part shows a peak of the same shape, isolated
against a zero background since a bare atom absorbs nothing outside its
own potential.

![SPECTER's transmission function through C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.11.](../assets/images/transmission-function-linescan-kirkland.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
SPECTER's transmission function through C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.11.
///

The coherent bright-field image is the Fresnel diffraction pattern of
that transmission function under the Scherzer-condition CTF above:
concentric rings around each atom, growing more pronounced with atomic
number. Both panels below share the same grayscale scale, 0.72 (black) to
1.03 (white), the range Kirkland's own caption states.

![SPECTER's coherent bright-field image of C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.12.](../assets/images/coherent-bright-field-image-kirkland.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
SPECTER's coherent bright-field image of C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.12.
///

The line scan below is a horizontal slice through that image, through the
atom centers. The depth and width of the dip at every element coincide
with the textbook curve at the resolution of the plot.

![SPECTER's bright-field line scan through C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.13.](../assets/images/coherent-bright-field-linescan-kirkland.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
SPECTER's bright-field line scan through C, Si, Cu, Au and U, compared against Kirkland's Fig. 5.13.
///

## References

- Kirkland, E. J. (2010). *Advanced computing in electron microscopy* (2nd
  ed.). Springer.
  [doi:10.1007/978-1-4419-6533-2](https://doi.org/10.1007/978-1-4419-6533-2)
  Ch. 5, Appendix C.
- Lobato, I., & Van Dyck, D. (2014). An accurate parameterization for
  scattering factors, electron densities and electrostatic potentials for
  neutral atoms that obey all physical constraints. *Acta Crystallographica
  Section A: Foundations and Advances*, 70(6), 636–649.
  [doi:10.1107/S205327331401643X](https://doi.org/10.1107/S205327331401643X)
- Nakane, T., Kotecha, A., Sente, A., McMullan, G., Masiulis, S., Brown,
  P. M. G. E., et al. (2020). Single-particle cryo-EM at atomic resolution.
  *Nature*, 587(7832), 152–156.
  [doi:10.1038/s41586-020-2829-0](https://doi.org/10.1038/s41586-020-2829-0)
- Peng, L.-M., Ren, G., Dudarev, S. L., & Whelan, M. J. (1996). Robust
  parameterization of elastic and absorptive electron atomic scattering
  factors. *Acta Crystallographica Section A*, 52(2), 257–276.
  [doi:10.1107/S0108767395014371](https://doi.org/10.1107/S0108767395014371)
  (gemmi's `c4322` table, used as SPECTER's per-element fallback.)
- Scherzer, O. (1949). The theoretical resolution limit of the electron
  microscope. *Journal of Applied Physics*, 20(1), 20–29.
  [doi:10.1063/1.1698233](https://doi.org/10.1063/1.1698233)
- Shtyrov, A., Wilson, H., Slowik, D., Yamashita, K., Li, J., Wojdyr, M.,
  et al. (2026). Measurement of atomic scattering factors by cryoelectron
  microscopy. *Proceedings of the National Academy of Sciences*, 123(19),
  e2528758123.
  [doi:10.1073/pnas.2528758123](https://doi.org/10.1073/pnas.2528758123)
  (Bonded-species parameterization, as implemented by
  [`sffit`](https://github.com/as2875/sffit).)
- Vagin, A. A., Steiner, R. A., Lebedev, A. A., Potterton, L., McNicholas,
  S., Long, F., & Murshudov, G. N. (2004). REFMAC5 dictionary: Organization
  of prior chemical knowledge and guidelines for its use. *Acta
  Crystallographica Section D: Biological Crystallography*, 60(12),
  2184–2195.
  [doi:10.1107/S0907444904023510](https://doi.org/10.1107/S0907444904023510)
- Vojtěchovský, J., Chu, K., Berendzen, J., Sweet, R. M., & Schlichting, I.
  (1999). Crystal structures of myoglobin-ligand complexes at near-atomic
  resolution. *Biophysical Journal*, 77(4), 2153–2174.
  [doi:10.1016/S0006-3495(99)77056-6](https://doi.org/10.1016/S0006-3495(99)77056-6)
- Wanner, M., Bach, D., Gerthsen, D., Werner, R., & Tesche, B. (2006).
  Electron holography of thin amorphous carbon films: Measurement of the mean
  inner potential and a thickness-independent phase shift. *Ultramicroscopy*,
  106(4–5), 341–345.
  [doi:10.1016/j.ultramic.2005.10.004](https://doi.org/10.1016/j.ultramic.2005.10.004)
- Wojdyr, M. (2022). GEMMI: A library for structural biology. *Journal of
  Open Source Software*, 7(73), 4200.
  [doi:10.21105/joss.04200](https://doi.org/10.21105/joss.04200)
- Yesibolati, M. N., Laganà, S., Sun, H., Beleggia, M., Kathmann, S. M.,
  Kasama, T., & Mølhave, K. (2020). Mean inner potential of liquid water.
  *Physical Review Letters*, 124(6), 065502.
  [doi:10.1103/PhysRevLett.124.065502](https://doi.org/10.1103/PhysRevLett.124.065502)
