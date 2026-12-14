# Manage the PDB cache

A config that names a structure by accession code (`pdb_source` in a
particle, micrograph, tomogram, potential or match config) fetches the
structure from RCSB the first time it is needed, which requires network
access, and keeps the downloaded file for reuse. The cache lies outside any
project, at `~/.cache/specter/pdb` by default, so a structure is downloaded
once per user and shared by every project that references it.

## Referencing a structure

`pdb_source` takes either a 4-character PDB accession code or a path to a
local `.pdb`/`.cif` file:

```toml
pdb_source = "6qzp"                           # downloaded into the cache
pdb_source = "/data/structures/mystruct.cif"  # read in place, never copied
```

An accession code is fetched and written into the cache. A local file is
read where it lies and is never copied into the cache; only its parsed form
is stored there (see [Clearing the cache](#clearing-the-cache)). Both forms
are accepted wherever a config names a structure: as an ordinary field of
the particle, micrograph, potential and match configs; inside the inline
tables of a tomogram config's `targets` and `filler` lists (under
`[targets]` and `[filler]` in `configs/tomogram.toml`); and in each
`[[membrane_transmembrane_specs]]` table. A `[[filaments]]` entry names its
monomer structure with `code`, which takes the same two forms. A config can
mix accession codes and local files.

## Locating the cache

```bash
specter cache dir
```

prints the resolved cache directory without inspecting its contents. The
directory is the first of the following that applies:

1. `$SPECTER_PDB_CACHE`, if set.
2. `$XDG_CACHE_HOME/specter/pdb`, if `$XDG_CACHE_HOME` is set.
3. `~/.cache/specter/pdb`.

Setting `$XDG_CACHE_HOME` relocates the cache of every XDG-aware tool, and
setting `$SPECTER_PDB_CACHE` moves only this one. Either places the cache on
scratch storage on a cluster whose home directories are small:

```bash
export SPECTER_PDB_CACHE=/scratch/$USER/specter-pdb-cache
```

Set the variable in the shell profile or the job script so that every
`specter` invocation uses the same location.

A single run can use another directory without changing the environment.
The particle, micrograph, tomogram, potential and match configs each carry a
`pdb_cache_dir` field, set in the TOML or with `--pdb_cache_dir`; left
unset, it resolves to the directory above. The `specter cache` commands
always act on the environment-resolved directory, never on a per-run
override.

## Inspecting the cache

```bash
specter cache info
```

reports the resolved directory, the number of downloaded structures, the
number of parsed entries, and the total size on disk:

```text
Location: /home/user/.cache/specter/pdb
Structures: 32
Parsed entries: 57
Size: 130.4 MB
```

`Structures` counts downloaded files only. `Parsed entries` is usually the
larger number, since one structure has a separate entry for each combination
of parse settings, and a structure supplied by path has parsed entries
without a download.

An empty or absent cache is reported as such:

```text
Location: /home/user/.cache/specter/pdb
Empty -- nothing downloaded yet.
```

## Clearing the cache

```bash
specter cache clean
```

deletes the entire cache directory, after confirming how much it will free:

```text
Delete 32 cached structure(s) and 57 parsed entr(ies) (130.4 MB) from /home/user/.cache/specter/pdb? [y/N]:
```

Pass `-y`/`--yes` to skip the prompt in a script:

```bash
specter cache clean --yes
```

```text
✓ Removed 32 structure(s) and 57 parsed entr(ies), 130.4 MB freed.
```

Running `clean` on an empty or absent cache does nothing:

```text
Nothing to clean -- /home/user/.cache/specter/pdb does not exist.
```

Clearing the cache is always safe, because everything it holds can be
produced again. It holds two kinds of file:

- **Downloads.** A structure fetched by accession code is fetched again from
  RCSB when next needed.
- **Parsed structures**, under `parsed/`. Turning a structure file into atom
  positions, elements and bonded-species types is the dominant cost of using
  a structure that is already downloaded, so the result is kept: parsing a
  220,000-atom assembly takes 16.7 seconds, against 0.09 seconds to read the
  arrays back. A parsed entry is keyed on its source file's path, size and
  modification time, along with every setting that changes the result, so a
  structure edited in place is parsed again. A cleared entry is recomputed
  from its source file.
