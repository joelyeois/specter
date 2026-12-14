# Command line

`specter` is the command-line entry point to the package. Each `simulate`,
`build`, `reconstruct` and `match` subcommand reads an optional TOML config,
applies the flags given on the command line on top of it, and calls into
`specter.pipelines`. For these commands the flags and the config fields are
the same settings under two spellings, so every entry of the reference can
be written either way. The utility groups `align`, `jobs`, `cache` and
`convert` take no config: `align` brings a map onto its symmetry axes or
onto another map, `jobs` reads the records that tracked runs have written,
`cache` inspects and clears the PDB download cache, and `convert` rewrites
particle metadata between CryoSPARC and RELION formats.
[Configure a run](../../user-guide/configuration.md) covers the config file,
and the [command-line guides](../../user-guide/particle-stack.md) apply each
command to a task. `specter --version` prints the installed version.

Three rules apply throughout the reference.

**A flag that is not passed is not applied.** A flag given on the command
line overrides one field of a config and leaves the other fields as the
config set them. The Default column is the value a field takes when neither
the config nor a flag sets it. `_required_` marks a setting with no default,
which must be supplied through `--config` or through its flag before the
command starts. `_none_` marks an optional setting that is unset by default.

**`--config` is optional.** Without it every setting takes its built-in
default, so only the required settings must be passed as flags. The worked
examples in [`configs/`](https://github.com/joelyeois/specter/tree/main/configs)
are a starting point.

**Flags are grouped into panels.** The bolded group above each table is the
panel `--help` prints the flag under, in the same order, which is also the
order in which the matching file in `configs/` declares its TOML tables.
Settings whose default is usually correct come last, in a panel called
`Advanced`, or in several `Advanced: <subject>` panels on the `simulate`
commands. `specter build ice` has no advanced panel.

## Every command

--8<-- "docs-includes/cli-index.md"
