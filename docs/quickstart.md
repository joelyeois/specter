# Quickstart

This page takes a fresh checkout to a first simulated particle stack. It
needs no config file and no input data: the structure is fetched from the
PDB.

## 1. Install

```bash
git clone https://github.com/joelyeois/specter.git
cd specter
uv sync
source .venv/bin/activate
```

`specter --help` lists the commands once the environment is active.
[Installation](installation.md) covers CUDA versions, conda and pip.

A CUDA GPU is recommended. Every command also runs on the CPU, and a
`--device cuda` default falls back to the CPU when no GPU is available, but
the larger examples in these docs then take much longer.

!!! note "Hydrogens need the Monomer Library"

    The default scattering factors type each atom by its bonded neighbours,
    hydrogens included, and deposited structures rarely carry hydrogens.
    SPECTER runs without the
    [Monomer Library](installation.md#monomer-library-for-shtyrov-scattering-factors)
    and warns once, but a large share of the atoms then fall back to
    per-element factors. Install it before producing data to keep.

## 2. Simulate a particle stack

```bash
--8<-- "docs-includes/walkthrough/command_line-command.txt"
```

The command downloads [6BDF](https://www.rcsb.org/structure/6BDF), the 20S
proteasome (Campbell et al. 2015), renders its electrostatic potential,
places it in amorphous ice among copies of itself, and images eight
particles at random orientations and defocus values. On one NVIDIA L40 the
run takes about three seconds:

```{ .text .output }
--8<-- "docs-includes/walkthrough/command_line-run.txt"
```

The stack and a RELION-format STAR file (Scheres 2012) with each particle's
pose and transfer function are written to `particles/` under the current
directory.

## 3. Look at the result

```python
--8<-- "docs-figures/walkthrough/command_line.py:read"
```

```{ .text .output }
--8<-- "docs-includes/walkthrough/command_line-read.txt"
```

![Eight particles written by the command above, as written and low-pass filtered to 10 Å.](assets/images/walkthrough/command_line-stack.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
The eight particles, titled with their defocus. The top row is the stack as
written. The bottom row is low-pass filtered to 10 Å for display.
///

At the default 20 e⁻/Å² a single particle is barely visible, as in a real
micrograph. The STAR file imports into RELION as it is.

## 4. Change a setting

Every setting is a flag. A larger stack at a higher dose on a K3 camera:

```bash
specter simulate particles \
    --pdb_source 6bdf \
    --n_particles 200 \
    --dose 40 \
    --detector_model k3_300kv
```

`specter simulate particles --help` lists every flag with its default. Once
a run has more than a few settings, keep them in a TOML file and pass it
with `--config`; [Configure a run](user-guide/configuration.md) explains how
files and flags combine. The example configs are in the repository's
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs)
directory and are not installed with the package.

## 5. The same stack from Python

The command line is built on the `specter.imaging` objects, which expose each
stage of image formation:

```python
--8<-- "docs-figures/walkthrough/basic_examples.py:particles"
```

## Where to go next

| Goal | Page |
|---|---|
| Templates for a micrograph, a tilt series, a cellular specimen and a reconstruction | [Basic examples](basic-examples.md) |
| Learn the Python objects one stage of image formation at a time | [Walkthrough](walkthrough/index.md) |
| Run a workflow from the command line | [Command-line guides](user-guide/particle-stack.md) |
| Make simulated images match an experimental dataset | [Match an experimental dataset](user-guide/dataset-twin.md) |
| Understand the physics behind a setting | [Theory](concepts/index.md) |

## References

- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach to
  cryo-EM structure determination. *Journal of Structural Biology*, 180(3),
  519–530.
  [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
