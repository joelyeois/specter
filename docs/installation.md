# Installation

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or conda/pip
- A CUDA GPU is recommended. Every simulation and reconstruction component
  also runs on the CPU, and a `cuda` device setting falls back to the CPU
  when no GPU is available, at a large cost in speed.
- On macOS the CUDA-only dependencies (CuPy, cuFINUFFT, NVML) are not
  installed and their CPU equivalents are used.

## Install

```bash
git clone https://github.com/joelyeois/specter.git
cd specter

uv sync
source .venv/bin/activate
```

`uv sync` installs SPECTER itself alongside its dependencies, in editable
mode, so no separate `uv pip install -e .` step is needed.

!!! success "Verify installation"
    After installation, verify that the CLI is available:

        specter --help

    You should see output similar to the following:

         Usage: specter [OPTIONS] COMMAND [ARGS]...

         SPECTER command-line interface.

        ╭─ Options ────────────────────────────────────────────────────────────────────╮
        │ --version  -V  Show the version and exit.                                    │
        │ --help     -h  Show this message and exit.                                   │
        ╰──────────────────────────────────────────────────────────────────────────────╯
        ╭─ Commands ───────────────────────────────────────────────────────────────────╮
        │ align        Align a map to its symmetry axes, or to another map.            │
        │ build        Build specimen volumes and reusable assets.                     │
        │ cache        Inspect and clear the cache of downloaded PDB/mmCIF structures. │
        │ convert      Convert particle metadata between CryoSPARC and RELION.         │
        │ ghostbuster  Reconstruct 3D volumes from experimental images.                │
        │ jobs         Inspect and compare tracked SPECTER jobs.                       │
        │ match        Derive simulation settings that match an experimental dataset.  │
        │ reconstruct  Reconstruct 3D volumes from experimental images.                │
        │ simulate     Simulate cryo-EM and cryo-ET data.                              │
        ╰──────────────────────────────────────────────────────────────────────────────╯

## Choosing a CUDA version

The two CUDA-flavoured pins in `pyproject.toml` are not fixed requirements.
Edit both to match your driver:

```toml
# 1. which PyTorch build uv resolves
[[tool.uv.index]]
name = "pytorch-cu121"
url = "https://download.pytorch.org/whl/cu121"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu121" }

# 2. which CuPy wheel provides the GPU distance transform
dependencies = [
    "cupy-cuda12x>=13.0; sys_platform != 'darwin'",
]
```

Change both together, to the row matching the CUDA version your driver
supports (`nvidia-smi` reports it top-right):

| Your CUDA | PyTorch index URL | CuPy package |
|---|---|---|
| 11.8 | `https://download.pytorch.org/whl/cu118` | `cupy-cuda11x` |
| 12.1 (default) | `https://download.pytorch.org/whl/cu121` | `cupy-cuda12x` |
| 12.4 | `https://download.pytorch.org/whl/cu124` | `cupy-cuda12x` |
| 12.6+ | `https://download.pytorch.org/whl/cu126` | `cupy-cuda12x` |
| none (CPU only) | `https://download.pytorch.org/whl/cpu` | remove the line |

Renaming the index in both places is fine: `name` is arbitrary, it has
to match what `[tool.uv.sources]` points at. Newer CUDA builds may also imply a
newer minimum `torch`: `cu126` wheels start at torch 2.6, for instance.

!!! tip "You may not need to change the PyTorch pin at all"

    CUDA has minor-version compatibility: any 12.x build runs on a driver that
    supports 12.0 (≥ 525.60.13 on Linux), so a 12.4 or 12.8 driver runs the
    default cu121 wheels fine. The pin only needs changing for CUDA 11, for
    ROCm/CPU-only, or when you want a newer runtime.

    `uv pip install --torch-backend auto` detects your driver and picks the
    matching PyTorch build. It works on uv's `pip` interface
    only, not `uv sync`, so treat it as an alternative to editing the pin
    rather than a replacement for it.

A mismatched CuPy wheel fails safely: the membrane geometry
(`specimen/membrane/_geometry.py`) warns and falls back to `scipy`'s CPU
distance transform. A
mismatched **PyTorch** build fails at CUDA init instead of degrading.

Installing with pip instead of uv bypasses `[tool.uv.index]` (a
uv-specific setting) and gives you PyPI's default PyTorch build. Use
`pip install torch --index-url <url from the table>` to pick the build
yourself.

## Optional extras

- `docs`: build these docs locally (`uv sync --extra docs`).

!!! note "GPU distance transforms"

    CuPy is a core dependency, so a plain `uv sync` installs the GPU
    distance transforms the membrane geometry uses.

    On macOS no `cupy-cuda12x` wheels exist, so `uv sync` skips CuPy and
    the membrane geometry runs `scipy`'s CPU distance transform. The same
    path is taken on a machine with no CUDA device available at runtime.

## Monomer Library (for Shtyrov scattering factors)

The default `shtyrov` parameterization (Shtyrov et al. 2026) fits scattering
factors per *bonded species* rather than per element: SPECTER types an atom
by what it is bonded to, so a methyl carbon reads `C(HHHC)` and a water
oxygen reads `O(HH)`. Twenty of the forty-two tabulated species contain hydrogen.

Deposited structures almost never include hydrogens, since typical
resolution does not resolve them. The
[Monomer Library](https://github.com/MonomerLibrary/monomers) (Vagin et al.
2004) supplies them instead, the same chemical-component dictionary
[REFMAC](https://www.ccp4.ac.uk/html/refmac5.html) and
[Coot](https://www2.mrc-lmb.cam.ac.uk/personal/pemsley/coot/) use. SPECTER
does not bundle it: it runs roughly 1.5 GB, and carries its own license.

Without it, every H-containing species fails to match and those atoms fall
back to per-element Peng factors (Peng et al. 1996). Measured on myoglobin
(PDB 1A6M; Vojtěchovský et al. 1999), that is about **44% of a
hydrogen-free protein**. SPECTER still runs, and warns once per process.

```bash
git clone https://github.com/MonomerLibrary/monomers.git
export CLIBD_MON=/path/to/monomers      # add to ~/.bashrc to persist
```

A partial clone is enough if disk is tight:

```bash
git clone --filter=blob:none --sparse https://github.com/MonomerLibrary/monomers.git
cd monomers && git sparse-checkout set a c d g h i l m n p s t v w y
```

`$CLIBD_MON` is the variable [CCP4](https://www.ccp4.ac.uk/) already uses,
so an existing CCP4 install needs no extra setup. SPECTER expands `~` and
`$VAR` in the path, and a path that does not exist fails immediately rather
than silently degrading to Peng.

The variable does not have to be exported globally. It can be set for a
single command:

```bash
CLIBD_MON=~/monomers specter build tomogram --config configs/tomogram.toml
```

or, in a notebook, from any cell before the structures are read (the path is
resolved per call, not at import):

```python
import os
os.environ["CLIBD_MON"] = os.path.expanduser("~/monomers")
```

A run can also name the library in its own config, which is what to prefer
when the result needs to be reproducible from the config alone: unlike
`pdb_cache_dir`, this choice changes the rendered potential, so a config that
omits it does not fully describe what it produced.

```toml
monomer_library_path = "~/monomers"
```

```bash
specter build tomogram --config configs/tomogram.toml --monomer_library_path ~/monomers
```

`monomer_library_path` is available on `specter simulate particles`,
`specter simulate micrograph`, `specter build tomogram`,
`specter build potential` and `specter match particles`. It takes
precedence over `$CLIBD_MON`; left unset, the variable still applies, so
nothing that already relies on it needs changing.

Python callers can still override it per structure:

```python
from specter.pdb import PDB

pdb = PDB("1a6m", compute_atom_species=True,
          monomer_library_path="/path/to/monomers")
```

!!! note "What changes when a library is present"

    SPECTER adds hydrogens from the library's ideal geometry, then takes
    coordinates, elements, and species from that completed model. A
    hydrogen-free deposition therefore roughly **doubles in atom count**
    (myoglobin: 1,445 → 2,668), typing coverage rises from ~56% to ~99%, and
    the rendered potential changes by 20-30% relative RMS. SPECTER excludes
    hydrogens whose position is chemically ambiguous (a rotatable hydroxyl,
    or both tautomer hydrogens of a histidine) rather than rendering them.

    Structures that already carry hydrogens keep them where they were
    deposited; only a structure with none gets hydrogens added. See
    `readd_hydrogens` to override, below.

For what `readd_hydrogens` controls and how it interacts with typing coverage,
see [Hydrogen coordinates](concepts/atomic-potentials.md#hydrogen-coordinates)
in Concepts.

## Installing with conda/pip instead

```bash
conda create -n specter python=3.11
conda activate specter
pip install -e .
```

`pip install -e .` reads the full dependency list from `pyproject.toml`, so
you do not need a separate requirements file.

To install the optional extras (see above) via pip instead of `uv sync`:

```bash
pip install -e ".[docs]"      # build docs locally
```

## Next steps

The [Quickstart](quickstart.md) simulates a first particle stack with one
command. [Basic examples](basic-examples.md) has complete templates, and the
[walkthrough](walkthrough/index.md) introduces the Python objects one stage
at a time.

## References

- Peng, L.-M., Ren, G., Dudarev, S. L., & Whelan, M. J. (1996). Robust
  parameterization of elastic and absorptive electron atomic scattering
  factors. *Acta Crystallographica Section A*, 52(2), 257–276.
  [doi:10.1107/S0108767395014371](https://doi.org/10.1107/S0108767395014371)
- Shtyrov, A., Wilson, H., Slowik, D., Yamashita, K., Li, J., Wojdyr, M., et
  al. (2026). Measurement of atomic scattering factors by cryoelectron
  microscopy. *Proceedings of the National Academy of Sciences*, 123(19),
  e2528758123.
  [doi:10.1073/pnas.2528758123](https://doi.org/10.1073/pnas.2528758123)
- Vagin, A. A., Steiner, R. A., Lebedev, A. A., Potterton, L., McNicholas, S.,
  Long, F., & Murshudov, G. N. (2004). REFMAC5 dictionary: Organization of
  prior chemical knowledge and guidelines for its use. *Acta
  Crystallographica Section D: Biological Crystallography*, 60(12),
  2184–2195.
  [doi:10.1107/S0907444904023510](https://doi.org/10.1107/S0907444904023510)
- Vojtěchovský, J., Chu, K., Berendzen, J., Sweet, R. M., & Schlichting, I.
  (1999). Crystal structures of myoglobin-ligand complexes at near-atomic
  resolution. *Biophysical Journal*, 77(4), 2153–2174.
  [doi:10.1016/S0006-3495(99)77056-6](https://doi.org/10.1016/S0006-3495(99)77056-6)
