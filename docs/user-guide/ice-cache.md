# Build an ice library

`specter build ice` generates a library of amorphous-ice configurations for
the simulation commands to draw from. SPECTER ships such a library inside the
package, and every simulation uses it by default, so most users do not need
this command. For the underlying physics, see
[Ice structure](../concepts/ice.md).

`GradientSKIcemaker` generates amorphous ice by optimising water positions
against the structure factor \(S(k)\) and the ML-BOP energy (Chan et al.
2019) of low-density amorphous ice. The optimisation takes minutes for a
production-scale cell, which is too long to repeat per simulation. `IceBank`
therefore separates the two steps: each configuration is optimised and stored
once, and a simulation draws a randomly rotated, randomly translated crop
from one of them in milliseconds.

The bundled library, at `specter/ice_data/ice_cache`, holds 20 independent
configurations, each a 256 Å periodic cell generated at 1 Å/voxel.

## When to generate a library

A cached configuration is a set of continuous coordinates in Å, not a voxel
grid, and `IceBank` builds the voxelization kernel for the `dx` of each
request. The voxel size is therefore not fixed by the library: the bundled
one serves requests at 0.5, 1.0 or 2.0 Å/voxel alike. Three things do limit
it:

- **Physical cell size.** A request larger than the 256 Å cell in any
  dimension cannot be served by one crop, so `IceBank` draws several, places
  them side by side, and relaxes the seams between them. A cell large enough
  to serve the request outright is cheaper and has no seams.
- **The frequency range of the \(S(k)\) target.** `GradientSKIcemaker`
  optimises a configuration against a target on a k-grid set by its own `n`
  and `dx`, so its structure is constrained only up to the Nyquist frequency
  of that sampling: 0.5 Å\(^{-1}\) for the bundled `dx = 1.0`. A finer
  voxelization runs, but the structure above 0.5 Å\(^{-1}\) was not
  constrained by the optimisation. Where that fine structure matters to the
  result, generate at the `dx` of the simulation.
- **The number of configurations.** A large dataset can reuse crops of the 20
  bundled configurations often enough for the reuse to become visible.

## Generating a library

```bash
specter build ice --n_configs 8 --n 256 --dx 1.0 --device 0,1,2,3
```

The command writes `config_000.pt` to `config_007.pt` and a `manifest.json`
into `ice/`. Every setting has a built-in default, `--config` is optional,
and [`configs/ice.toml`](https://github.com/joelyeois/specter/tree/main/configs)
is the commented example. The
[command reference](../api/cli/build.md#specter-build-ice) lists every flag,
including the optimiser's step ceiling (`--n_steps`) and the anneal schedule
(`--anneal_hold_steps`, `--anneal_cool_steps`).

A simulation uses the library through `ice_cache_dir`, as a flag
(`--ice_cache_dir ice`) or in the table of the config that holds `ice_model`,
which is `[advanced]` in the shipped simulation configs:

```toml
[advanced]
ice_model = "gd"
ice_cache_dir = "ice"
```

A key may appear only once in a config, so edit the existing `ice_model` and
`ice_cache_dir` lines of a shipped config and do not add a second table.

## Cost

At the default geometry (\(n = 256\), \(dx = 1.0\) Å, 527,178 molecules), one
configuration takes 2.2 to 2.5 minutes on one NVIDIA L40, of which 80 to 95 s
is the ML-BOP anneal. The 20 bundled configurations took 0.73 GPU-hours. The
cost rises steeply with the cell: the number of molecules grows as \(n^3\),
and a finer `--dx` at the same physical cell enlarges the grid that every
loss evaluation transforms. [Performance and memory](performance.md#ice-libraries)
gives the breakdown, the kernels behind it, and a script that measures other
geometries.

Three properties of the command keep a long run manageable:

- **Configurations are divided among devices.** `--device 0,1,2,3` runs one
  worker process per GPU, each taking a disjoint share, so four GPUs finish
  a library about four times faster. Each device holds one configuration at
  a time.
- **Runs resume.** A configuration whose file already exists is skipped, so
  the same command after an interruption generates only what is missing.
  `--overwrite True` regenerates regardless.
- **Libraries extend.** Each configuration is named after the seed that
  produced it, so `--seed_start 8 --n_configs 8` adds eight configurations
  to an existing library and does not overwrite the first eight.

Every configuration records its `wall_time` (anneal included; the anneal
alone is `recipe.anneal_wall_time`) and `n_steps_actual`, and
`manifest.json` collects both for the library.

The output directory must not be the bundled `specter/ice_data/ice_cache`,
which ships with the package and is not to be modified.

## Checking what was generated

Each configuration records the \(S(k)\) loss and the ML-BOP energy per atom
it reached, and `manifest.json` collects them for the library. Both are
measurements, not pass/fail criteria, and neither has a threshold that holds
in isolation:

- The \(S(k)\) loss is measured on the coordinates as they are read back, so
  it includes the cost of storing them (see
  [Coordinate storage](performance.md#coordinate-storage)) and is a property
  of the file as well as of convergence. At \(n = 256\), \(dx = 1.0\) the
  bundled library spans \(2\times10^{-4}\) to \(0.016\), median
  \(3\times10^{-3}\), and nearly all of it lies in the few cube-corner bins
  beyond the Nyquist sphere.
- The ML-BOP energy per atom is a structural diagnostic, and
  \(-0.413\) eV/atom is the target in each configuration's `recipe`. Annealed
  configurations reach it: the bundled ones lie between \(-0.4139\) and
  \(-0.4148\) eV/atom, with 75.0% to 75.3% of their molecules
  four-coordinated.

`stopped_early` states whether the loss plateaued within the step budget or
the budget ran out first. The command prints the spread of the \(S(k)\) loss
across the library when it finishes. An outlier against its own library is
meaningful; an absolute cutoff is not.

A library is one convergence level. `manifest.json` records the optimiser
settings under `optimizer` and the anneal schedule under `recipe.anneal`, and
configurations generated under different settings should not share a
directory. `--diagnostics True` also saves energy and \(S(k)\) figures for
the library, as `IceBank.plot_diagnostics` does.

A single small configuration shows what one entry records and how its
structure compares with the bundled library's:

```bash
--8<-- "docs-includes/cli-guides/ice_cache-command.txt"
```

```{ .text .output }
--8<-- "docs-includes/cli-guides/ice_cache-summary.txt"
```

![The Fourier amplitude of a 64 Å configuration's water positions against three bundled configurations.](../assets/images/cli-guides/ice_cache-structure.png){ width="700" style="display:block;margin:1.2em auto;" }
///caption
The rotationally averaged Fourier amplitude \(|F(k)|/\sqrt{N}\) of the
water positions, the square root of their structure factor, for the 64 Å
configuration above and the first three bundled 256 Å configurations. The
new configuration samples \(k\) four times more coarsely, since its cell is
a quarter the size, and follows the bundled curves through the first peak
at 3.7 Å (dotted) and the second maximum near 0.47 Å⁻¹.
///

## Limitations

- **Cells are cubic.** `IceBank` stores a single box length per configuration
  and filters candidates against it, so a non-cubic periodic cell has no
  representation. An anisotropic request is served, since it is a crop of a
  cubic cell.
- **The optimisation recipe is fixed.** The $S(k)$ target, the ML-BOP weight,
  and the $-0.413$ eV/atom energy target are properties of the phase of ice
  being reproduced and are not configurable. A library whose members were
  optimised under different recipes would have `IceBank` drawing from
  different phases of ice interchangeably.
- **One directory per library.** `IceBank` reads a single `cache_dir` and
  treats every `.pt` file in it as a member. To combine generated
  configurations with the bundled ones, copy both into a common directory.
  `IceBank` handles mixed cell sizes: a request is served only by a
  configuration large enough for it.

## References

- Chan, H., Cherukara, M. J., Narayanan, B., Loeffler, T. D., Benmore, C.,
  Gray, S. K., & Sankaranarayanan, S. K. R. S. (2019). Machine learning
  coarse grained models for water. *Nature Communications*, 10(1), 379.
  [doi:10.1038/s41467-018-08222-6](https://doi.org/10.1038/s41467-018-08222-6)
