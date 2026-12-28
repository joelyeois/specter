from __future__ import annotations

from pathlib import Path

import pytest

from specter.config import (
    PDB_CACHE_ENV_VAR,
    REPO_ROOT,
    IceCacheConfig,
    MicrographConfig,
    ParticleStackConfig,
    TiltSeriesConfig,
    TomogramConfig,
    apply_overrides,
    PROJECT_MARKER,
    ensure_project_root,
    find_specter_project_root,
    load_config,
    validate_config,
    parse_scalar_or_range,
)


def _write_toml(tmp_path: Path, text: str) -> str:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return str(path)


def test_load_config_flattens_tables(tmp_path: Path) -> None:
    path = _write_toml(
        tmp_path,
        """
        [potential]
        pdb_source = "6bdf"
        n_pixels = 128

        [microscope]
        voltage = 200.0
        """,
    )
    config = load_config(path)
    assert config.pdb_source == "6bdf"
    assert config.n_pixels == 128
    assert config.voltage == 200.0


def test_parse_scalar_or_range_accepts_numbers_lists_and_strings() -> None:
    """Numbers/lists (the TOML spelling) and strings (the CLI spelling) agree."""
    assert parse_scalar_or_range(20) == (20.0, 20.0)
    assert parse_scalar_or_range(20.0) == (20.0, 20.0)
    assert parse_scalar_or_range("20") == (20.0, 20.0)
    assert parse_scalar_or_range([5000, 15000]) == (5000.0, 15000.0)
    assert parse_scalar_or_range((5000.0, 15000.0)) == (5000.0, 15000.0)
    assert parse_scalar_or_range("5000,15000") == (5000.0, 15000.0)


def test_parse_scalar_or_range_rejects_more_than_two_values() -> None:
    with pytest.raises(ValueError):
        parse_scalar_or_range([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        parse_scalar_or_range("1,2,3")


@pytest.mark.parametrize(
    ("dose", "defocus"),
    [("40", "[8000.0, 12000.0]"), ('"40"', '"8000,12000"')],
    ids=["numeric", "legacy_string"],
)
def test_load_config_scalar_or_range_fields_accept_numeric_toml(
    tmp_path: Path, dose: str, defocus: str
) -> None:
    """Sampling fields read as plain TOML numbers/arrays, no quoting needed,
    and configs written before the numeric spelling keep working unchanged."""
    path = _write_toml(
        tmp_path,
        f"""
        [potential]
        pdb_source = "6bdf"

        [microscope]
        dose = {dose}

        [sampling]
        defocus = {defocus}
        """,
    )
    config = load_config(path)
    assert parse_scalar_or_range(config.dose) == (40.0, 40.0)
    assert parse_scalar_or_range(config.defocus) == (8000.0, 12000.0)


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_load_config_keeps_pdb_cache_dir_verbatim(
    tmp_path: Path, absolute: bool
) -> None:
    """A path the user wrote is theirs -- resolved against cwd, not rewritten."""
    written = str(tmp_path / "cache") if absolute else "my-cache"
    path = _write_toml(
        tmp_path, f'[potential]\npdb_source = "6bdf"\npdb_cache_dir = "{written}"\n'
    )
    config = load_config(path)
    assert config.pdb_cache_dir == written


def test_find_specter_project_root_walks_up_from_subdirectory(tmp_path: Path) -> None:
    """Running from inside an already-initialised project's subdirectory
    still resolves to the project root, not a stray new tree -- the whole
    point of the git-style search."""
    (tmp_path / ".specter").touch()
    subdir = tmp_path / "notebooks" / "nested"
    subdir.mkdir(parents=True)
    assert find_specter_project_root(subdir) == tmp_path.resolve()


def test_find_specter_project_root_prefers_nearest_ancestor(tmp_path: Path) -> None:
    """Two marked projects, one nested inside the other's subtree -- the
    nearer one wins, since that's the one actually enclosing cwd."""
    (tmp_path / ".specter").touch()
    inner = tmp_path / "other-project"
    inner.mkdir(parents=True)
    (inner / ".specter").touch()
    assert find_specter_project_root(inner) == inner.resolve()


def test_find_specter_project_root_defaults_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".specter").touch()
    monkeypatch.chdir(tmp_path)
    assert find_specter_project_root() == tmp_path.resolve()


def test_each_config_outputs_to_its_own_artifact_folder() -> None:
    """Folder name says what is inside, so two commands run in the same
    working directory don't pile results into a shared `output/`.

    Asserted through `resolve_output_dir` rather than off the field: the
    default is deliberately `None` on the dataclass, because which default
    applies depends on whether the run is tracked.
    """
    from specter.pipelines._common import resolve_output_dir

    for config, artifact in (
        (ParticleStackConfig(pdb_source="6bdf"), "particles"),
        (MicrographConfig(pdb_source="6bdf"), "micrographs"),
        (TiltSeriesConfig(), "tiltseries"),
        (TomogramConfig(), "tomograms"),
    ):
        assert config.output_dir is None
        assert resolve_output_dir(config, artifact) == artifact


def test_ensure_project_root_creates_the_marker_non_interactively(
    tmp_path: Path,
) -> None:
    """A batch job or CI run must never block on a confirmation prompt."""
    root = ensure_project_root(tmp_path, interactive=False)
    assert root == tmp_path.resolve()
    assert (tmp_path / PROJECT_MARKER).is_file()


def test_ensure_project_root_reuses_an_ancestor_marker(tmp_path: Path) -> None:
    """Running from a subdirectory joins the existing project rather than
    marking a second root inside it -- what keeps job numbering continuous."""
    (tmp_path / PROJECT_MARKER).touch()
    subdir = tmp_path / "analysis" / "run3"
    subdir.mkdir(parents=True)

    assert ensure_project_root(subdir, interactive=False) == tmp_path.resolve()
    assert not (subdir / PROJECT_MARKER).exists()


def test_ensure_project_root_declined_raises_rather_than_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answering "no" must not then write the job tree into that directory."""
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    with pytest.raises(SystemExit):
        ensure_project_root(tmp_path, interactive=True)
    assert not (tmp_path / PROJECT_MARKER).exists()


def test_find_specter_project_root_never_creates_a_marker(tmp_path: Path) -> None:
    """The pure lookup is what non-main DDP ranks call, so it must not
    race its siblings by creating anything."""
    assert find_specter_project_root(tmp_path) == tmp_path.resolve()
    assert not (tmp_path / PROJECT_MARKER).exists()


@pytest.mark.parametrize(
    ("xdg", "specter", "expected"),
    [
        ("scratch-cache", None, "scratch-cache/specter/pdb"),
        ("xdg", "explicit", "explicit"),
        (None, "elsewhere", "elsewhere"),
    ],
    ids=["xdg_cache_home", "specter_beats_xdg", "specter_env_var"],
)
def test_pdb_cache_env_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    xdg: str | None,
    specter: str | None,
    expected: str,
) -> None:
    """$SPECTER_PDB_CACHE beats $XDG_CACHE_HOME, which beats the default.

    Honouring XDG is what lets an HPC user move the cache onto scratch
    for every XDG-aware tool at once, instead of per-tool.
    """
    from specter.config import default_pdb_cache_dir

    if xdg is not None:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / xdg))
    if specter is None:
        monkeypatch.delenv(PDB_CACHE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(PDB_CACHE_ENV_VAR, str(tmp_path / specter))
    assert default_pdb_cache_dir() == str(tmp_path / expected)
    assert ParticleStackConfig(pdb_source="6bdf").pdb_cache_dir == str(
        tmp_path / expected
    )


def test_load_config_tilt_series_parses_scalar_fields(tmp_path: Path) -> None:
    path = _write_toml(
        tmp_path,
        """
        [specimen]
        voxel_size = 5.0

        [tilt_geometry]
        n_tilts = 21
        tilt_axis = "x"
        """,
    )
    config = load_config(path, TiltSeriesConfig)
    assert config.voxel_size == 5.0
    assert config.n_tilts == 21
    assert config.tilt_axis == "x"


def test_load_config_names_unknown_fields_and_renames(tmp_path):
    """A stale or mistyped table used to surface as a bare
    `TypeError: __init__() got an unexpected keyword argument`, which names
    the key but not what to write instead. `[[grid]]` in particular shipped
    commented-out in the canonical config before it became
    `[[carbon_film]]`, so a copied-and-uncommented block hits this."""
    from specter.config import TomogramConfig, load_config

    stale = tmp_path / "stale.toml"
    stale.write_text("[[grid]]\nhole_radius = 6000.0\n")
    with pytest.raises(ValueError, match=r"renamed to 'carbon_film'"):
        load_config(str(stale), TomogramConfig)

    typo = tmp_path / "typo.toml"
    typo.write_text("[specimen]\nv_siz = 5.0\n")
    with pytest.raises(ValueError, match="unknown TomogramConfig field"):
        load_config(str(typo), TomogramConfig)


def test_load_config_rejects_a_field_set_in_two_tables(tmp_path: Path) -> None:
    """Tables flatten into one namespace, so a key set twice used to be
    resolved silently by table order."""
    from specter.config import load_config

    twice = tmp_path / "twice.toml"
    twice.write_text(
        'pdb_source = "1abc"\n[imaging]\nvoltage = 300.0\n[advanced]\nvoltage = 200.0\n'
    )
    with pytest.raises(ValueError, match=r"'voltage' in \[imaging\], \[advanced\]"):
        load_config(str(twice))

    top = tmp_path / "top.toml"
    top.write_text('pdb_source = "1abc"\nvoltage = 300.0\n[imaging]\nvoltage = 200.0\n')
    with pytest.raises(ValueError, match="the top level"):
        load_config(str(top))


def test_renamed_specimen_chunk_size_says_what_to_write_instead(tmp_path):
    """`specimen_chunk_size` shipped uncommented in the canonical micrograph
    config, so every existing copy of it carries the old spelling. Without an
    alias entry the rename to `crowd_chunk_size` greets those users with a bare
    "unknown field", which names the key but not the fix."""
    from specter.config import MicrographConfig, load_config

    stale = tmp_path / "stale.toml"
    stale.write_text("[specimen]\nspecimen_chunk_size = 8\n")
    with pytest.raises(ValueError, match=r"renamed to 'crowd_chunk_size'"):
        load_config(str(stale), MicrographConfig)


def test_apply_overrides_rejects_unknown_field() -> None:
    """A misnamed override must fail loudly, not attach a field nothing reads."""
    config = ParticleStackConfig(pdb_source="1abc")
    with pytest.raises(ValueError, match="no such field"):
        apply_overrides(config, {"deltav_v": 1e-5})


def test_build_config_options_preserves_mixed_case_field_names() -> None:
    """
    Click must not lowercase a mixed-case field into a name no field matches.

    `--deltaV_V` used to arrive as "deltav_v", so apply_overrides set an
    attribute nothing reads and the flag silently did nothing.
    """
    from specter.cli._click_options import build_config_options

    names = {opt.name for opt in build_config_options(ParticleStackConfig)}
    assert "deltaV_V" in names
    assert "deltaI_I" in names
    assert "deltav_v" not in names


@pytest.mark.parametrize(
    ("given", "expected"), [("auto", "auto"), ("12", 12), (None, "auto")]
)
def test_an_int_or_auto_flag_takes_either(given: str | None, expected: object) -> None:
    """`int | Literal["auto"]` fields take an integer or the word on the CLI,
    and an unpassed flag leaves the config's own value."""
    import click
    from click.testing import CliRunner

    from specter.cli._click_options import build_config_options, collect_overrides
    from specter.config import ReconstructionConfig, apply_overrides

    @click.command(params=build_config_options(ReconstructionConfig))
    @click.pass_context
    def cmd(ctx: click.Context, **_: object) -> None:
        config = ReconstructionConfig(cs_path="a.cs", images_path="a.mrc", dose=40.0)
        apply_overrides(config, collect_overrides(ctx, exclude=set()))
        click.echo(repr(config.micro_batchsize))

    args = [] if given is None else ["--micro_batchsize", given]
    result = CliRunner().invoke(cmd, args)
    assert result.exit_code == 0, result.output
    assert result.output.strip() == repr(expected)

    bad = CliRunner().invoke(cmd, ["--micro_batchsize", "half"])
    assert bad.exit_code == 2
    assert "neither an integer nor one of 'auto'" in bad.output


def test_bulk_materials_do_not_follow_the_structure_scattering_factors() -> None:
    """
    Ice is a bulk material, so it is parameterized independently.

    Shtyrov fits bonded species of biomolecules over 0.011-0.62 1/A. A mean
    inner potential is a k=0 quantity, so reading one off those fits
    extrapolates below their own data -- measurably: ice comes out 13% under
    the holography value that way, against 8% over for Kirkland, which is
    per-element and valid at k=0. The structure and the ice therefore get
    different defaults on purpose, and changing one must not move the other.
    """
    config = ParticleStackConfig(pdb_source="1abc")
    assert config.scattering_factors == "shtyrov"
    assert config.bulk_scattering_factors == "kirkland"

    for factors in ("shtyrov", "kirkland", "lobato"):
        config.scattering_factors = factors  # type: ignore[assignment]
        assert config.bulk_scattering_factors == "kirkland"

    # Same on the micrograph side -- one vocabulary across commands.
    assert MicrographConfig(pdb_source="1abc").bulk_scattering_factors == "kirkland"


# --- validation -----------------------------------------------------------
# Every one of these used to reach the simulation. The numeric ones surfaced
# ~10 s later as ZeroDivisionError / "tensor with negative dimension" /
# "cannot convert float NaN to integer", naming nothing the user typed; the
# rest ran to completion and produced a plausible-looking, meaningless result.


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_pixels", 0),
        ("n_pixels", -32),
        ("pixel_size", 0.0),
        ("pixel_size", -1.0),
        ("n_particles", 0),
        ("n_particles", -5),
        ("voltage", 0.0),
        ("voltage", -300.0),
        ("dose", 0.0),
        ("dose", -20.0),
        ("alpha", -0.1),
        ("alpha", 1.5),
        ("cs", -2.0),
        ("ice_thickness", -100.0),
        ("batchsize", 0),
        ("batchsize", -4),
    ],
)
def test_validate_rejects_impossible_values(field: str, value: object) -> None:
    config = ParticleStackConfig(pdb_source="6bdf")
    setattr(config, field, value)
    with pytest.raises(ValueError, match=field):
        validate_config(config)


@pytest.mark.parametrize("field,value", [("dose", "60,20"), ("defocus", "15000,5000")])
def test_validate_rejects_reversed_ranges(field: str, value: str) -> None:
    """`--dose 60,20` sampled between 60 and 20, silently giving nothing like
    the intended range."""
    config = ParticleStackConfig(pdb_source="6bdf")
    setattr(config, field, value)
    with pytest.raises(ValueError, match="reversed"):
        validate_config(config)


def test_validate_rejects_invalid_literal_from_toml(tmp_path: Path) -> None:
    """
    Click validates a --flag against its Choice; a TOML file bypasses that.

    Nothing enforces a `Literal` at runtime, so `scattering_model = "banana"`
    in a config file used to sail through to the simulator.
    """
    path = _write_toml(
        tmp_path,
        """
        [models]
        pdb_source = "6bdf"
        scattering_model = "banana"
        """,
    )
    config = load_config(path)
    with pytest.raises(ValueError, match="scattering_model"):
        validate_config(config)


def test_validate_rejects_missing_input_files(tmp_path: Path) -> None:
    config = ParticleStackConfig(pdb_source="6bdf")
    config.cs_path = str(tmp_path / "nope.cs")
    with pytest.raises(ValueError, match="cs_path"):
        validate_config(config)


def test_validate_accepts_list_valued_fields() -> None:
    """
    Scalar bounds must skip fields holding a pair or a list of specs.

    bead_roughness is "one number, or a [low, high] pair", and `[0.0, 0.2] < 0`
    is a TypeError rather than a check -- which is exactly how the first
    version of this validation failed.
    """
    config = TomogramConfig()
    config.bead_roughness = [0.0, 0.2]
    validate_config(config)

    config.bead_roughness = [-0.5, 0.2]
    with pytest.raises(ValueError, match="bead_roughness"):
        validate_config(config)


def test_validate_accepts_every_shipped_config() -> None:
    """The configs specter ships must themselves pass validation."""
    for name, cls in (
        ("particle.toml", ParticleStackConfig),
        ("micrograph.toml", MicrographConfig),
        ("tiltseries.toml", TiltSeriesConfig),
        ("tomogram.toml", TomogramConfig),
    ):
        config = load_config(str(REPO_ROOT / "configs" / name), cls)
        validate_config(config)


# readd_hydrogens is `bool | Literal["auto"]` so a TOML can use the natural
# `true`/`false` as well as "auto". The union flattens to bool for the CLI flag,
# the same way batchsize's `int | Literal["auto"]` flattens to int.
@pytest.mark.parametrize(
    "written,expected", [('"auto"', "auto"), ("true", True), ("false", False)]
)
def test_readd_hydrogens_accepts_auto_and_booleans(tmp_path, written, expected):
    from specter.config import ParticleStackConfig, load_config

    cfg_file = tmp_path / "c.toml"
    cfg_file.write_text(
        f'[potential]\npdb_source = "1a6m"\nreadd_hydrogens = {written}\n'
    )
    cfg = load_config(str(cfg_file), ParticleStackConfig)
    assert cfg.readd_hydrogens == expected


@pytest.mark.parametrize("pipeline", ["particles", "micrograph"])
def test_hydrogen_settings_reach_pdb(monkeypatch, pipeline):
    """Both pipelines forward readd_hydrogens and monomer_library_path into PDB.

    The library location used to come from $CLIBD_MON alone, on the grounds
    that a config field would restate the variable the Monomer Library already
    documents. It is a field as well now, for the reason `pdb_cache_dir` is one
    despite $SPECTER_PDB_CACHE -- except more so, since the library changes the
    rendered potential rather than only where downloads land, and a run should
    be reproducible from its own recorded config. Unset still falls back to
    $CLIBD_MON, so nothing that relied on the variable changes.
    """
    import specter.imaging._specimen as specimen_module
    import specter.pipelines._micrograph as micrograph_module
    import specter.pipelines._particles as particles_module
    from specter.config import MicrographConfig, ParticleStackConfig

    # run_micrograph reads its model through Structure.from_pdb.
    mod, cls, run, pdb_home = (
        (particles_module, ParticleStackConfig, "run_particle_stack", particles_module)
        if pipeline == "particles"
        else (micrograph_module, MicrographConfig, "run_micrograph", specimen_module)
    )
    seen: dict = {}

    class _Stop(Exception):
        pass

    def _spy(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(pdb_home, "PDB", _spy)
    cfg = cls(
        pdb_source=str(Path(__file__).parent / "test_data" / "1mbo.cif"),
        readd_hydrogens=False,
        monomer_library_path="/some/monomers",
    )
    with pytest.raises(_Stop):
        getattr(mod, run)(cfg)

    assert seen["readd_hydrogens"] is False
    assert seen["monomer_library_path"] == "/some/monomers"


def test_tomogram_generator_carries_the_monomer_library_path():
    """
    `specter build tomogram` forwards the field too.

    The spy test above covers the two single-structure pipelines, which call
    PDB directly. The tomogram path instead hands the value to
    TomogramSpecimenGenerator, which spreads it across three build sites
    (the concurrent PDB cache, a per-spec fallback, and filament rendering)
    plus every MembraneGenerator it constructs -- so what matters here is
    that the generator received it at all.
    """
    from specter.config import TomogramConfig
    from specter.pipelines import build_tomogram_generator

    # One target, since the generator refuses a specimen with nothing in it.
    # Construction does not fetch or render, so the local fixture never has
    # to be read and no network is touched.
    cfg = TomogramConfig(
        target_shape=[16, 16, 16],
        voxel_size=10.0,
        targets=[
            {
                "pdb_source": str(Path(__file__).parent / "test_data" / "1mbo.cif"),
                "n_copies": 1,
            }
        ],
        filler=[],
        filler_from_pei2016=False,
        device="cpu",
        monomer_library_path="/some/monomers",
    )
    assert build_tomogram_generator(cfg).monomer_library_path == "/some/monomers"


# ---------------------------------------------------------------------------
# Physics knobs a generator accepts must be reachable from its config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_cls,scatter",
    [
        ("ParticleStackConfig", "Specimen.scatter"),
        ("MicrographConfig", "Sample.scatter"),
        ("TiltSeriesConfig", "TiltSeries.__init__"),
    ],
)
def test_envelope_knobs_are_reachable_from_every_simulate_config(
    config_cls: str, scatter: str
) -> None:
    """
    A knob one command exposes and another hides is drift, not design.

    `bfactor` and `klim` were applied by all three simulators but settable
    only on the particle stack, because each pipeline forwards its config
    fields by hand and these two were never added to the other two lists.
    Nothing failed: the knob was simply inert.
    """
    import dataclasses
    import inspect

    import specter.config as config_mod
    import specter.imaging as imaging
    from specter.settings import Propagation

    cfg = getattr(config_mod, config_cls)
    owner, method = scatter.split(".")
    fields = {f.name for f in dataclasses.fields(cfg)}
    params = inspect.signature(getattr(getattr(imaging, owner), method)).parameters
    propagation_fields = {f.name for f in dataclasses.fields(Propagation)}

    assert "bfactor" in inspect.signature(imaging.ExitWave.apply_ctf).parameters
    assert "propagation" in params, f"{scatter} no longer takes the Propagation fields"
    assert "klim" in propagation_fields
    assert "oversample" in propagation_fields
    for knob in ("bfactor", "klim", "oversample"):
        assert knob in fields, f"{config_cls} cannot set {knob}"


@pytest.mark.parametrize(
    "cls,body,field",
    [
        (
            ParticleStackConfig,
            '[specimen]\npdb_source = "6bdf"\nassembly = "false"\n',
            "assembly",
        ),
        (TomogramConfig, '[picks]\nwrite_picks = "false"\n', "write_picks"),
        (IceCacheConfig, '[output]\noverwrite = "false"\n', "overwrite"),
    ],
)
def test_quoted_boolean_is_rejected(tmp_path, cls, body, field) -> None:
    """A quoted boolean must not silently mean its opposite.

    TOML writes booleans unquoted, but quoting them is a YAML/JSON habit,
    and `"false"` loads as a non-empty STRING -- which is truthy. Every
    config had a field where that inverted the meaning silently:
    `assembly` renders the biological assembly instead of the asymmetric
    unit, and `overwrite` would let a run destroy an existing ice library.
    Silently wrong is worse than loudly broken, which is why this is
    checked rather than left to convention."""
    path = tmp_path / "c.toml"
    path.write_text(body)
    with pytest.raises(ValueError, match="must be true or false"):
        validate_config(load_config(str(path), cls))


def test_type_check_accepts_every_legitimate_spelling(tmp_path) -> None:
    """The check reads each field's DECLARED union, so deliberately wide
    ones keep working. `ScalarOrRange` is `str | float | int | list[float]`
    and accepts "5000,15000" on purpose, since a CLI flag can only carry a
    string. An int also satisfies a float field, so `voltage = 300` needs
    no decimal point."""
    path = tmp_path / "c.toml"
    for body in (
        '[specimen]\npdb_source = "6bdf"\nassembly = false\n',
        '[specimen]\npdb_source = "6bdf"\n[microscope]\nvoltage = 300\n',
        '[specimen]\npdb_source = "6bdf"\n[sampling]\ndefocus = [5000.0, 15000.0]\n',
        '[specimen]\npdb_source = "6bdf"\n[sampling]\ndefocus = "5000,15000"\n',
        '[specimen]\npdb_source = "6bdf"\n[microscope]\ndose = 20\n',
    ):
        path.write_text(body)
        validate_config(load_config(str(path), ParticleStackConfig))


def test_an_unpadded_uneven_ice_profile_warns() -> None:
    """
    The FFT joins a micrograph's opposite edges, so ice that differs between
    them needs pad_fft; level, uniform ice does not and stays quiet.
    """
    import warnings

    for field, value in (("ice_profile", "wedge"), ("ice_tilt", 0.1)):
        config = MicrographConfig(pdb_source="6bdf")
        setattr(config, field, value)
        with pytest.warns(UserWarning, match="pad_fft"):
            validate_config(config)
        config.pad_fft = True
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            validate_config(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_config(MicrographConfig(pdb_source="6bdf", ice_profile="meniscus"))


def test_a_leading_tilde_in_a_path_field_is_expanded(tmp_path) -> None:
    """
    A shell expands ``~`` before a program sees it, but not inside a TOML
    string or a quoted flag; left verbatim, ``pdb_cache_dir = "~/.cache/..."``
    made a directory literally named ``~`` in the working directory. Path
    fields expand it, in the file and in overrides, and nothing else does.
    """
    import os

    path = tmp_path / "particle.toml"
    path.write_text(
        '[specimen]\npdb_source = "6bdf"\npdb_cache_dir = "~/.cache/specter/pdb"\n'
    )
    config = load_config(str(path), ParticleStackConfig)
    assert config.pdb_cache_dir == os.path.expanduser("~/.cache/specter/pdb")
    apply_overrides(config, {"output_dir": "~/runs", "filename": "~stack"})
    assert config.output_dir == os.path.expanduser("~/runs")
    assert config.filename == "~stack"


def test_simulation_and_reconstruction_default_to_one_curvature_sign() -> None:
    """A default stack reconstructed with defaults must use one Ewald-sphere
    sign: the particle help says a mismatch costs resolution."""
    import dataclasses

    from specter.config import ParticleStackConfig, ReconstructionConfig

    def default(cls: type) -> str:
        (field,) = (
            f for f in dataclasses.fields(cls) if f.name == "ews_curvature_sign"
        )
        return field.default

    assert default(ParticleStackConfig) == default(ReconstructionConfig) == "negative"


def test_dose_symmetric_scheme_alternates_outwards_from_zero() -> None:
    from specter.config import tilt_series_angles

    def angles(**kwargs) -> list[float]:
        return tilt_series_angles(TiltSeriesConfig(**kwargs))

    span = {"min_tilt_angle": -6, "max_tilt_angle": 6, "n_tilts": 5}
    assert angles(**span) == [-6, -3, 0, 3, 6]
    assert angles(**span, tilt_scheme="dose_symmetric") == [0, 3, -3, 6, -6]
    # Spacings float32 cannot hold still pair up, positive first.
    uneven = angles(
        min_tilt_angle=-50, max_tilt_angle=50, n_tilts=42, tilt_scheme="dose_symmetric"
    )
    assert all(
        p > 0 and p == pytest.approx(-m, abs=1e-4)
        for p, m in zip(uneven[::2], uneven[1::2])
    )


def test_tilt_angles_keep_the_listed_order_and_refuse_a_second_geometry() -> None:
    from specter.config import tilt_series_angles, validate_config

    listed = [0.0, 3.0, 6.0, -3.0, -6.0]
    for given in ("0,3,6,-3,-6", [0, 3, 6, -3, -6]):
        config = TiltSeriesConfig(tilt_angles=given)
        validate_config(config)
        assert tilt_series_angles(config) == listed

    with pytest.raises(ValueError, match="n_tilts, tilt_scheme cannot be set"):
        validate_config(
            TiltSeriesConfig(
                tilt_angles=listed, n_tilts=5, tilt_scheme="dose_symmetric"
            )
        )
    for bad in ("", "0,three", [0.0, 95.0], [float("nan")], []):
        with pytest.raises(ValueError, match="tilt_angles"):
            validate_config(TiltSeriesConfig(tilt_angles=bad))
