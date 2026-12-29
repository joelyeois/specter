"""
`--help` puts the advanced flags last, and says nothing machine-specific.

Panel order is set by the order options are emitted, not by the order fields
happen to be declared on the config dataclass. Before `build_config_options`
ordered its output by the group list, a single advanced field declared early
(`MicrographConfig.pdb_cache_dir`, field #3) pulled the whole "Advanced"
panel to the top of `--help`, above every flag a first run actually sets.
"""

from __future__ import annotations

import pytest

from specter.cli._click_options import build_config_options
from specter.cli.build import _ICE_GROUPS, _POTENTIAL_GROUPS, _TOMOGRAM_GROUPS
from specter.cli.match import _MATCH_PARTICLE_GROUPS, _MATCH_TILT_SERIES_GROUPS
from specter.cli.reconstruct import (
    _RECONSTRUCT_PARTICLE_GROUPS,
    _RECONSTRUCT_TOMOGRAM_GROUPS,
)
from specter.cli.refine import _REFINE_CTF_GROUPS, _REFINE_POSES_GROUPS
from specter.cli.simulate import (
    _MICROGRAPH_GROUPS,
    _PARTICLE_STACK_GROUPS,
    _TILT_SERIES_GROUPS,
)
from specter.config import (
    CTFRefinementConfig,
    PoseRefinementConfig,
    IceCacheConfig,
    MatchConfig,
    MicrographConfig,
    ParticleStackConfig,
    PotentialConfig,
    ReconstructionConfig,
    TiltSeriesConfig,
    TiltSeriesMatchConfig,
    TomogramConfig,
    TomogramReconstructionConfig,
)

#: (config dataclass, its CLI group list). `build ice` has no "Advanced"
#: panel: every one of its handful of flags is a setting a library build
#: genuinely has to choose.
GROUPED_CONFIGS = [
    (ParticleStackConfig, _PARTICLE_STACK_GROUPS),
    (MicrographConfig, _MICROGRAPH_GROUPS),
    (TiltSeriesConfig, _TILT_SERIES_GROUPS),
    (TomogramConfig, _TOMOGRAM_GROUPS),
    (IceCacheConfig, _ICE_GROUPS),
    (PotentialConfig, _POTENTIAL_GROUPS),
    (ReconstructionConfig, _RECONSTRUCT_PARTICLE_GROUPS),
    (TomogramReconstructionConfig, _RECONSTRUCT_TOMOGRAM_GROUPS),
    (MatchConfig, _MATCH_PARTICLE_GROUPS),
    (TiltSeriesMatchConfig, _MATCH_TILT_SERIES_GROUPS),
    (CTFRefinementConfig, _REFINE_CTF_GROUPS),
    (PoseRefinementConfig, _REFINE_POSES_GROUPS),
]


@pytest.mark.parametrize(
    "config_cls,groups", GROUPED_CONFIGS, ids=lambda x: getattr(x, "__name__", "")
)
def test_every_flag_has_a_panel(config_cls: type, groups: list) -> None:
    """A field left out of the groups falls into rich-click's catch-all
    "Options" panel next to --help, where it reads as a CLI mechanism rather
    than a setting. build_config_options rejects that rather than rendering it."""
    options = build_config_options(config_cls, field_groups=groups)
    assert [o.name for o in options] == [n for _, names in groups for n in names]


@pytest.mark.parametrize(
    "config_cls,groups", GROUPED_CONFIGS, ids=lambda x: getattr(x, "__name__", "")
)
def test_advanced_panels_are_last(config_cls: type, groups: list) -> None:
    """Panels render in the order rich-click first sees them, so emission
    order is panel order. A command with many advanced flags splits them by
    subject ("Advanced: ice", ...); those panels stay together at the end."""
    advanced = [title.startswith("Advanced") for title, _ in groups]
    if not any(advanced):
        pytest.skip(f"{config_cls.__name__} has no Advanced panel")
    first = advanced.index(True)
    assert all(advanced[first:])


def test_shown_defaults_are_not_machine_specific() -> None:
    """`pdb_cache_dir`'s real default is computed from $HOME, so rendering it
    verbatim printed one developer's absolute path into every --help and into
    any documentation copied from it. What --help shows is the rule instead."""
    options = build_config_options(MicrographConfig, field_groups=_MICROGRAPH_GROUPS)
    shown = {o.name: o.shown_default for o in options}
    assert shown["pdb_cache_dir"] == "$SPECTER_PDB_CACHE, else ~/.cache/specter/pdb"
    assert not [v for v in shown.values() if str(v).startswith("/")]


def test_a_flag_shows_its_default_and_is_unset_until_typed() -> None:
    """`--help` reads the field's default from the option, a parse reads None:
    an unpassed flag must never override the config. A default of None is not
    shown at all, and a field with no default is marked required instead."""
    import click

    options = {
        o.name: o
        for o in build_config_options(MicrographConfig, field_groups=_MICROGRAPH_GROUPS)
    }
    command = click.Command("x", params=list(options.values()))
    parsing = click.Context(command)
    rendering = click.Context(command, resilient_parsing=True)

    assert options["voltage"].get_default(parsing) is None
    assert options["voltage"].get_default(rendering) == 300.0
    assert options["seed"].get_default(rendering) is None
    assert options["pdb_source"].required and not options["voltage"].required


def test_a_boolean_flag_is_true_bare_and_takes_a_word() -> None:
    """`--flag` alone means true, `--flag false` turns a default-on field off,
    and a `bool | "auto"` field takes its word too, in either spelling of the
    flag's name."""
    from click.testing import CliRunner

    from specter.cli._click_options import (
        build_config_command,
        collect_overrides,
    )
    from specter.config import MICROGRAPH_HELP

    seen: dict[str, object] = {}

    def callback(config: str | None, **_: object) -> None:
        import click

        seen.clear()
        seen.update(collect_overrides(click.get_current_context(), {"config"}))

    command = build_config_command(
        "x", MicrographConfig, MICROGRAPH_HELP, _MICROGRAPH_GROUPS, callback, "s"
    )
    for args, expected in [
        (["--dose_envelope", "--seed", "3"], {"dose_envelope": True, "seed": 3}),
        (["--pad-fft", "false"], {"pad_fft": False}),
        (["--readd_hydrogens", "auto"], {"readd_hydrogens": "auto"}),
        (["--readd_hydrogens"], {"readd_hydrogens": True}),
    ]:
        result = CliRunner().invoke(command, args)
        assert result.exit_code == 0, result.output
        assert seen == expected

    bad = CliRunner().invoke(command, ["--readd_hydrogens", "maybe"])
    assert bad.exit_code == 2
    assert "neither a boolean" in bad.output


def test_a_renamed_flag_still_works_and_is_not_listed() -> None:
    """A deprecated spelling is rewritten to the current flag with a warning,
    for the config that declares it only, and stays out of --help."""
    from click.testing import CliRunner

    from specter.cli._click_options import (
        build_config_command,
        collect_overrides,
    )
    from specter.config import PARTICLE_STACK_HELP, RECONSTRUCTION_HELP

    seen: dict[str, object] = {}

    def callback(config: str | None, **_: object) -> None:
        import click

        seen.clear()
        seen.update(collect_overrides(click.get_current_context(), {"config"}))

    reconstruct = build_config_command(
        "x",
        ReconstructionConfig,
        RECONSTRUCTION_HELP,
        _RECONSTRUCT_PARTICLE_GROUPS,
        callback,
        "s",
    )
    with pytest.warns(FutureWarning, match="--cs_file is deprecated; use --cs_path"):
        result = CliRunner().invoke(reconstruct, ["--cs_file", "a.cs"])
    assert result.exit_code == 0, result.output
    assert seen == {"cs_path": "a.cs"}
    assert "cs_file" not in CliRunner().invoke(reconstruct, ["--help"]).output

    # ParticleStackConfig has a cs_path of its own, and never had a cs_file.
    simulate = build_config_command(
        "x",
        ParticleStackConfig,
        PARTICLE_STACK_HELP,
        _PARTICLE_STACK_GROUPS,
        callback,
        "s",
    )
    assert CliRunner().invoke(simulate, ["--cs_file", "a.cs"]).exit_code == 2


def test_grouping_rejects_a_stale_field_name() -> None:
    """A group naming a field that no longer exists silently does nothing,
    which is how a rename leaves the renamed flag unpanelled."""
    groups = [
        (title, [*names, "pdb_code"] if title == "Specimen" else names)
        for title, names in _MICROGRAPH_GROUPS
    ]
    with pytest.raises(ValueError, match="not a settable field"):
        build_config_options(MicrographConfig, field_groups=groups)


def test_grouping_rejects_an_ungrouped_field() -> None:
    with pytest.raises(ValueError, match="not in any group"):
        build_config_options(
            MicrographConfig, field_groups=[("Specimen", ["pdb_source"])]
        )
