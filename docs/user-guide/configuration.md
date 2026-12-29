# Configure a run

Every `specter simulate`, `build`, `reconstruct` and `match` command takes
its settings from two layers: an optional TOML config file, and flags on the
command line, which override individual fields of the file.

```bash
# No config: every setting takes its built-in default
specter simulate particles --pdb_source 6bdf

# A config file
specter simulate particles --config particle.toml

# A config file, with two fields overridden from the command line
specter simulate particles \
    --config particle.toml \
    --pdb_source 6bdf \
    --n_particles 200
```

The effective value of a field is the flag if one was typed, otherwise the
value in the TOML file if the file sets the field, otherwise the built-in
default. A command reads one config file.

`--config` is optional. A field with no default, such as `pdb_source`, is
marked `[required]` in `--help` and must be given as a flag or in the file;
the error names any that are missing.

## Example configs

The example configs are **not installed with the package.** They are kept in
the repository at
[`configs/`](https://github.com/joelyeois/specter/tree/main/configs), one
per command, and every `configs/...` path in these guides refers to them.
Clone the repository to obtain all of them, or download a single file:

```bash
curl -O https://raw.githubusercontent.com/joelyeois/specter/main/configs/particle.toml
```

A downloaded config must match the installed version. Field names change
between releases, and a config that names a field which no longer exists is
rejected by name.

| Command | Config dataclass | Example TOML |
|---|---|---|
| `specter simulate particles` | `ParticleStackConfig` | `configs/particle.toml` |
| `specter simulate micrograph` | `MicrographConfig` | `configs/micrograph.toml` |
| `specter simulate tiltseries` | `TiltSeriesConfig` | `configs/tiltseries.toml` |
| `specter build tomogram` | `TomogramConfig` | `configs/tomogram.toml` |
| `specter build ice` | `IceCacheConfig` | `configs/ice.toml` |
| `specter build potential` | `PotentialConfig` | `configs/potential.toml` |
| `specter reconstruct particles` | `ReconstructionConfig` | `configs/reconstruct.toml` |
| `specter reconstruct tomogram` | `TomogramReconstructionConfig` | `configs/reconstruct_tomogram.toml` |
| `specter refine ctf` | `CTFRefinementConfig` | `configs/refine_ctf.toml` |
| `specter refine poses` | `PoseRefinementConfig` | `configs/refine_poses.toml` |
| `specter match particles` | `MatchConfig` | none |
| `specter match tiltseries` | `TiltSeriesMatchConfig` | none |

Each of the twelve commands has its own config dataclass, and all but the
two `specter match` commands ship an example TOML. Every field a command
accepts appears, with its default and a one-line description, in the
command's `--help` output, in the [command reference](../api/cli/index.md)
and in the comments of its example TOML. A field left out of a config takes
its default, so a copy of the example file can be reduced to the fields a run
changes.

## TOML config files

A config file is a flat set of fields, grouped into tables for readability
only. `specter simulate particles`, for instance, reads a
`ParticleStackConfig`, whose fields `configs/particle.toml` places under
`[data]`, `[specimen]`, `[microscope]`, `[sampling]`, `[phase_plate]`,
`[absorption]`, `[models]`, `[postprocessing]`, `[compute]`, `[output]`,
`[job]` and `[advanced]`. The loader flattens every table into one namespace
before it validates the fields, so a field is read identically under any
table heading or under none. A field set in two tables is an error.

Each example config orders its tables as the panels of the command's
`--help` are ordered. The settings a first run has to decide come first, and
those whose default is usually right come last, under `[advanced]` where the
command has advanced settings. Where `--help` divides the advanced flags by
subject (`Advanced: ice`, `Advanced: crowding`, and so on), `[advanced]`
carries one comment section per panel, in the same order.

An unrecognised field in a TOML file is a load-time error that names the
key. When the key is the former name of a renamed field, the error names the
current spelling.

## CLI overrides

Every field of a config dataclass has a flag of the same name, generated from
the dataclass. Only the flags typed on the command line override the file: a
field present in the TOML and absent from the command line keeps the TOML's
value. The value `--help` prints under `[default: ...]` is the built-in
default of the field, which applies when neither the file nor a flag sets
it.

Flags are spelled as the fields are, with underscores; the hyphenated
spelling of every flag (`--pdb-source`) is accepted as well. A boolean field
takes a value (`--dose_envelope true`, `--pad_fft false`), and a bare
`--dose_envelope` means true.

A renamed field keeps its former spelling as a deprecated alias, both as a
TOML key and as a flag. The alias is accepted with a warning that names the
current spelling, and it is not listed in `--help`. The aliases are
`phaseshift` (now `phase_shift_rad`); `cs_file`, `mrc_file` and
`dose_per_angstrom` on `specter reconstruct particles` (now `cs_path`,
`images_path` and `dose`); `tilt_series`, `aln_file`, `ctf_file` and
`dose_per_angstrom` on `specter reconstruct tomogram` (now
`tilt_series_path`, `aln_path`, `ctf_path` and `dose_per_tilt`); and `box`
on `specter build potential` (now `n_pixels`). `specter reconstruct
particle` likewise remains a working name for `specter reconstruct
particles`.

Fields that hold a list of tables have no flag, because one command-line
token cannot represent such a list. Examples are the `targets` and `filler`
lists of a tomogram, written in `configs/tomogram.toml` as inline tables
under `[targets]` and `[filler]`, and its `[[membrane]]` tables. These
fields are set in the config file or from Python.

### Per-particle sampling fields on the command line

Some fields accept either a constant or a `[low, high]` range sampled per
particle, micrograph, or bead:

- `specter simulate particles`: `dose`, `defocus`, `coincidence_radius`,
  `astigmatism`, `astigmatism_angle`, `phase_shift_rad`, `tiltx`, `tilty`,
  `trefoil1`, `trefoil2` and `tetrafoil1` to `tetrafoil4`.
- `specter simulate micrograph`: `dose`, `defocus` and `coincidence_radius`.
- `specter build tomogram`: `bead_roughness`.

Two micrograph fields share the two-number spelling without being sampled:
`ice_thickness_range` gives a wedge's minimum and maximum thickness, and
`ice_hole_offset` gives the hole centre as `[x, y]`.

In TOML a range is a list: `defocus = [5000.0, 15000.0]`. A flag carries one
token, so the same range is written as a comma-separated string:
`--defocus 5000,15000`. The comma-separated spelling is also accepted inside
a TOML file.

## Validating a config from Python

Loading a TOML file and applying overrides are plain functions in
`specter.config`, independent of the command line:

```python
from specter.config import ParticleStackConfig, load_config, apply_overrides

config = load_config("configs/particle.toml", ParticleStackConfig)
apply_overrides(config, {"n_particles": 200, "device": "cuda:0"})
```

`apply_overrides` rejects a key that does not name a field.

## See also

- [Manage jobs](jobs.md): how `output_dir`, `project`, and `job_id` route a
  run's output.
- The individual command pages ([particle stack](particle-stack.md),
  [micrograph](micrograph.md), [tilt series](tilt-series.md), [build a
  tomogram](build-tomogram.md), [reconstruction](reconstruction.md), [ice
  cache](ice-cache.md)) for what each config's fields control.
