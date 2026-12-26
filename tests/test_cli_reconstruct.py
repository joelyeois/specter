"""Tests for `specter reconstruct particles` and the pipeline behind it.

The end-to-end tests fake the CryoSPARC `.cs` reader (the same `_FakeDataset`
trick as `test_cryosparc.py`) so a real reconstruction runs on CPU against a
tiny synthetic stack. That is what makes them cheap enough for CI while still
exercising the whole path: config -> `Ghostbuster` -> `Reconstructor` -> files
on disk.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import subprocess as proc
import queue
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pytest

from specter.config import (
    ReconstructionConfig,
    cryosparc_ref_for_halfset,
    validate_config,
)
from specter.ghostbuster import Ghostbuster
from specter.io import _cryosparc
from specter.pipelines._reconstruct import (
    _collect_halfset_result,
    _ghostbuster_kwargs,
    run_reconstruction,
)

_N_PARTICLES = 4
_BOX = 16


class _FakeDataset(dict):
    """Minimal stand-in for `cryosparc_tools`' Dataset, keyed as a real .cs file."""

    @classmethod
    def load(cls, csfile_path: str) -> "_FakeDataset":
        n = _N_PARTICLES
        dtype = np.float32
        rng = np.random.default_rng(0)
        return cls(
            {
                "alignments3D/shift": rng.normal(size=(n, 2)).astype(dtype),
                "alignments3D/psize_A": np.full(n, 1.5, dtype=dtype),
                "ctf/cs_mm": np.full(n, 2.7, dtype=dtype),
                "ctf/df_angle_rad": rng.normal(size=n).astype(dtype),
                "ctf/df1_A": (rng.normal(size=n) + 10000).astype(dtype),
                "ctf/df2_A": (rng.normal(size=n) + 10000).astype(dtype),
                "ctf/amp_contrast": np.full(n, 0.1, dtype=dtype),
                "ctf/accel_kv": np.full(n, 300.0, dtype=dtype),
                "alignments3D/pose": rng.normal(size=(n, 3)).astype(dtype),
                "alignments3D/split": np.array([0, 1, 0, 1]),
                "ctf/tilt_A": np.zeros((n, 2), dtype=dtype),
                "ctf/phase_shift_rad": np.zeros(n, dtype=dtype),
                "ctf/shift_A": np.zeros((n, 2), dtype=dtype),
                "ctf/trefoil_A": np.zeros((n, 2), dtype=dtype),
                "ctf/tetra_A": np.zeros((n, 4), dtype=dtype),
                "alignments3D/alpha": np.ones(n, dtype=dtype),
                "ctf/anisomag": np.zeros((n, 4), dtype=dtype),
                # A well-formed pair: the stack is in the .cs file's row order,
                # and blob/idx says so. Ghostbuster checks rather than assumes.
                "uid": np.arange(n, dtype=np.uint64),
                "blob/path": np.array(["particles.mrc"] * n),
                "blob/idx": np.arange(n),
            }
        )


@pytest.fixture
def particle_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A fake .cs file (contents never read) and a real, tiny particle stack."""
    monkeypatch.setattr(_cryosparc, "Dataset", _FakeDataset)

    cs_file = tmp_path / "particles.cs"
    cs_file.write_bytes(b"")

    mrc_file = tmp_path / "particles.mrc"
    rng = np.random.default_rng(0)
    images = rng.normal(size=(_N_PARTICLES, _BOX, _BOX)).astype(np.float32)
    with mrcfile.new(str(mrc_file), overwrite=True) as mrc:
        mrc.set_data(images)

    return cs_file, mrc_file


@pytest.fixture
def real_particle_data(tmp_path: Path) -> tuple[Path, Path]:
    """A genuine .cs file on disk (not monkeypatched) and a tiny particle stack.

    `multiprocessing`'s ``spawn`` context starts a fresh interpreter that
    doesn't inherit `particle_data`'s monkeypatch on `_cryosparc.Dataset` --
    gold-standard mode spawns exactly that kind of subprocess per halfset, so
    it needs a real, loadable file instead.
    """
    from cryosparc.dataset import Dataset

    n = _N_PARTICLES
    dtype = np.float32
    rng = np.random.default_rng(0)
    dataset = Dataset(
        allocate={
            "alignments3D/shift": rng.normal(size=(n, 2)).astype(dtype),
            "alignments3D/psize_A": np.full(n, 1.5, dtype=dtype),
            "ctf/cs_mm": np.full(n, 2.7, dtype=dtype),
            "ctf/df_angle_rad": rng.normal(size=n).astype(dtype),
            "ctf/df1_A": (rng.normal(size=n) + 10000).astype(dtype),
            "ctf/df2_A": (rng.normal(size=n) + 10000).astype(dtype),
            "ctf/amp_contrast": np.full(n, 0.1, dtype=dtype),
            "ctf/accel_kv": np.full(n, 300.0, dtype=dtype),
            "alignments3D/pose": rng.normal(size=(n, 3)).astype(dtype),
            "alignments3D/split": np.array([0, 1, 0, 1]),
            "ctf/tilt_A": np.zeros((n, 2), dtype=dtype),
            "ctf/phase_shift_rad": np.zeros(n, dtype=dtype),
            "ctf/shift_A": np.zeros((n, 2), dtype=dtype),
            "ctf/trefoil_A": np.zeros((n, 2), dtype=dtype),
            "ctf/tetra_A": np.zeros((n, 4), dtype=dtype),
            "alignments3D/alpha": np.ones(n, dtype=dtype),
            "ctf/anisomag": np.zeros((n, 4), dtype=dtype),
            # A well-formed pair: the stack is in this file's row order, which is
            # what blob/idx records.
            "blob/path": np.array(["particles.mrc"] * n),
            "blob/idx": np.arange(n),
        }
    )
    cs_file = tmp_path / "particles.cs"
    dataset.save(str(cs_file))

    mrc_file = tmp_path / "particles.mrc"
    images = rng.normal(size=(n, _BOX, _BOX)).astype(np.float32)
    with mrcfile.new(str(mrc_file), overwrite=True) as mrc:
        mrc.set_data(images)

    return cs_file, mrc_file


def _config(cs_file: Path, mrc_file: Path, output_dir: Path) -> ReconstructionConfig:
    """A config small and cheap enough to fit on CPU inside a test.

    ``output_dir`` keeps every run's job.json under tmp_path -- every run
    is tracked now, there's no untracked output_dir to scope a test to
    instead.
    """
    return ReconstructionConfig(
        cs_path=str(cs_file),
        images_path=str(mrc_file),
        dose=40.0,
        test_run=True,
        bin_factor=4,
        batchsize=2,
        device="cpu",
        num_workers=0,
        output_dir=str(output_dir),
    )


# ---------------------------------------------------------------------------
# Config -> Ghostbuster wiring
# ---------------------------------------------------------------------------


def test_ghostbuster_kwargs_are_all_real_constructor_arguments() -> None:
    """Every field the pipeline forwards names an actual `Ghostbuster` argument.

    `_ghostbuster_kwargs` forwards by subtraction (every field except a
    denylist), so a new config field that is *not* a Ghostbuster argument
    would otherwise surface as a TypeError only once someone runs the
    command with real data.
    """
    config = ReconstructionConfig(cs_path="a.cs", images_path="b.mrc", dose=1)
    accepted = set(inspect.signature(Ghostbuster.__init__).parameters)
    forwarded = set(_ghostbuster_kwargs(config))

    assert forwarded <= accepted, sorted(forwarded - accepted)
    assert "run_dir" not in forwarded


def test_every_config_field_is_forwarded_or_deliberately_held_back() -> None:
    """No config field silently does nothing.

    A field is either a `Ghostbuster` argument or one of the run-layout
    fields the pipeline consumes itself. There is no third category, and a
    field that fell into one would be accepted by the CLI and then ignored.
    """
    from specter.pipelines._reconstruct import _NON_GHOSTBUSTER_FIELDS
    from specter.settings import Propagation

    config = ReconstructionConfig(cs_path="a.cs", images_path="b.mrc", dose=1)
    all_fields = {f.name for f in fields(config)}
    kwargs = _ghostbuster_kwargs(config)
    # The Propagation fields are forwarded as one `propagation` argument,
    # except `alpha`: Ghostbuster weighs it against the .cs file's own value,
    # so it goes to Ghostbuster directly.
    propagation_fields = {f.name for f in fields(Propagation)} & all_fields
    assert propagation_fields - {"alpha"} <= _NON_GHOSTBUSTER_FIELDS
    assert "alpha" in kwargs
    assert isinstance(kwargs["propagation"], Propagation)
    assert all_fields == (set(kwargs) - {"propagation"}) | _NON_GHOSTBUSTER_FIELDS


@pytest.mark.parametrize("alpha", [None, 0.0, 0.25])
def test_alpha_override_reaches_ghostbuster(alpha: float | None) -> None:
    """`--alpha` is forwarded as Ghostbuster's own override, and an unset
    one (None) still builds a valid `Propagation` rather than handing it a
    None it would reject."""
    config = ReconstructionConfig(
        cs_path="a.cs", images_path="b.mrc", dose=1, alpha=alpha
    )
    kwargs = _ghostbuster_kwargs(config)
    assert kwargs["alpha"] == alpha


# ---------------------------------------------------------------------------
# Per-halfset CryoSPARC reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cryosparc_ref", "halfset", "expected"),
    [
        (None, "A", None),
        (None, "gold", None),
        # A single path is shared by whichever halfset runs.
        ("a.mrc", "A", "a.mrc"),
        ("a.mrc", "B", "a.mrc"),
        ("a.mrc", "all", "a.mrc"),
        # A pair gives each halfset its own.
        ("a.mrc,b.mrc", "A", "a.mrc"),
        ("a.mrc,b.mrc", "B", "b.mrc"),
        (" a.mrc , b.mrc ", "B", "b.mrc"),
    ],
)
def test_cryosparc_ref_for_halfset(
    cryosparc_ref: str | None, halfset: str, expected: str | None
) -> None:
    assert cryosparc_ref_for_halfset(cryosparc_ref, halfset) == expected


def test_gold_halfset_b_gets_its_own_cryosparc_reference() -> None:
    """Halfset B is compared against CryoSPARC's half-map B, not half-map A.

    `halfset="gold"` reconstructs both halves from one config, so without the
    pair form both would be plotted against whichever single reference was
    given -- silently mislabelling half B's FSC overlay as "CryoSPARC" while
    showing CryoSPARC's *other* half. The gold workers reach `Ghostbuster`
    through `_ghostbuster_kwargs` with `halfset` already narrowed to A or B,
    which is where the pair is resolved.
    """
    config = ReconstructionConfig(
        cs_path="a.cs",
        images_path="b.mrc",
        dose=1,
        cryosparc_ref="half_A.mrc,half_B.mrc",
    )

    config.halfset = "A"
    assert _ghostbuster_kwargs(config)["cryosparc_ref"] == "half_A.mrc"

    config.halfset = "B"
    assert _ghostbuster_kwargs(config)["cryosparc_ref"] == "half_B.mrc"


def test_cryosparc_ref_pair_validates_both_halves(
    particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Both halves of a pair are checked for existence, not just the first."""
    cs_file, mrc_file = particle_data
    config = _config(cs_file, mrc_file, tmp_path / "out")
    real = tmp_path / "ref_A.mrc"
    real.write_bytes(b"")

    config.cryosparc_ref = f"{real},{tmp_path / 'nope_B.mrc'}"
    with pytest.raises(ValueError, match="nope_B.mrc.*no such file"):
        validate_config(config)

    config.cryosparc_ref = f"{real},{real}"
    validate_config(config)


def test_cryosparc_ref_rejects_malformed_and_meaningless_pairs(
    particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Three paths is never meaningful, and a pair is meaningless for "all"."""
    cs_file, mrc_file = particle_data
    config = _config(cs_file, mrc_file, tmp_path / "out")
    real = tmp_path / "ref_A.mrc"
    real.write_bytes(b"")

    config.cryosparc_ref = f"{real},{real},{real}"
    with pytest.raises(ValueError, match="pair"):
        validate_config(config)

    config.cryosparc_ref = f"{real},"
    with pytest.raises(ValueError, match="pair"):
        validate_config(config)

    # "all" is one volume from every particle, so there is no second half to
    # reference -- a pair there means the user expected a split that isn't
    # happening.
    config.cryosparc_ref = f"{real},{real}"
    config.halfset = "all"
    with pytest.raises(ValueError, match='halfset="all"'):
        validate_config(config)


def test_missing_input_file_fails_before_any_work(tmp_path: Path) -> None:
    config = ReconstructionConfig(
        cs_path=str(tmp_path / "nope.cs"),
        images_path=str(tmp_path / "nope.mrc"),
        dose=40.0,
    )
    with pytest.raises(ValueError, match="images_path.*no such file"):
        run_reconstruction(config)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_run_reconstruction_writes_a_numbered_job_directory(
    particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Leaving project unset doesn't mean untracked: it's still numbered,
    just under output_dir's implicit default project (no project-name
    segment) instead of a named one."""
    cs_file, mrc_file = particle_data
    output_dir = tmp_path / "out"
    config = _config(cs_file, mrc_file, output_dir)
    config.halfset = "all"  # single-run path; gold-standard is covered separately

    run_reconstruction(config)

    job_dir = output_dir / "reconstructions" / "J001"
    assert (job_dir / "volume.mrc").exists()
    # No params.json/metrics.json of its own -- job.json is the only JSON.
    assert [p.name for p in job_dir.glob("*.json")] == ["job.json"]

    job = json.loads((job_dir / "job.json").read_text())
    assert job["project"] is None
    assert job["params"]["dose"] == 40.0
    # results_summary()'s hparams (voxel_size etc.) and metrics, folded in
    # rather than written to their own file.
    assert job["params"]["results"]["voxel_size"]
    assert job["params"]["results"]["metrics"]
    assert job["params"]["device"] == "cpu"
    assert job["params"]["test_run"] is True


def test_linear_ctf_model_reconstructs_from_a_config(
    particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """`scattering_model="ctf"` (the no-Ewald-correction forward model) passes
    config validation and runs the whole reconstruction path."""
    cs_file, mrc_file = particle_data
    output_dir = tmp_path / "out"
    config = _config(cs_file, mrc_file, output_dir)
    config.halfset = "all"
    config.scattering_model = "ctf"
    config.rotate_mode = "surface"
    validate_config(config)

    run_reconstruction(config)

    volume = mrcfile.read(output_dir / "reconstructions" / "J001" / "volume.mrc")
    assert np.isfinite(volume).all() and np.abs(volume).max() > 0


def test_run_reconstruction_halfsets_share_one_job(
    particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """The A/B workflow: two runs into one pinned job, side by side, and
    both halfsets' results survive in job.json.

    This is what the jobs branch exists for -- `halfset` is excluded
    from the job parameter log, so the second run resumes into the same
    directory instead of failing the identical-settings check.

    This is the manual alternative to `halfset="gold"` (CLAUDE.md: "this is
    how a manual halfset='A' then halfset='B' pair shares one [job]"). Both
    calls run in-process (no subprocess -- that's only `halfset="gold"`), so
    the monkeypatched `particle_data` fixture is fine here, unlike the
    gold-standard tests. Before `_merge_halfset_results`, `job.log`'s plain
    `dict.update` meant halfset B's `job.log({"results": ...})` replaced the
    whole `results` value, discarding halfset A's metrics entirely even
    though `volume_A.mrc` was still sitting on disk right next to it. The
    merge does not depend on `project`; setting one here also pins that
    `run_reconstruction` forwards it into the job path.
    """
    cs_file, mrc_file = particle_data
    output_dir = tmp_path / "out"

    for halfset in ("A", "B"):
        config = _config(cs_file, mrc_file, output_dir)
        config.project = "test-project"
        config.job_id = "J005"
        config.halfset = halfset  # type: ignore[assignment]
        run_reconstruction(config)

    job_dir = output_dir / "test-project" / "reconstructions" / "J005"
    assert (job_dir / "volume_A.mrc").exists()
    assert (job_dir / "volume_B.mrc").exists()
    # job.json already has the full config; a tracked run no longer writes
    # a redundant reconstruct_config_{A,B}.json copy of the same thing.
    assert not (job_dir / "reconstruct_config_A.json").exists()
    assert not (job_dir / "reconstruct_config_B.json").exists()

    job = json.loads((job_dir / "job.json").read_text())
    assert job["status"] == "complete"
    assert job["params"]["dose"] == 40.0
    # Fields job.create's Ghostbuster-argument introspection can't see on its
    # own (test_run isn't a Ghostbuster constructor arg) still land in
    # job.json, logged separately by run_reconstruction.
    assert job["params"]["test_run"] is True
    assert job["params"]["device"] == "cpu"

    results = job["params"]["results"]
    assert set(results) == {"A", "B", "epochs"}
    assert results["A"]["metrics"], "halfset A's own results were discarded"
    assert results["B"]["metrics"]


def test_run_reconstruction_gold_standard_default(
    real_particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """Leaving halfset unset defaults to gold-standard: both halves, then FSC,
    with every resolution in job.json and nothing failing for want of a mask
    or reference.

    Needs `real_particle_data`, not the monkeypatched `particle_data` --
    gold-standard mode spawns a real subprocess per halfset, which doesn't
    inherit a pytest monkeypatch. Leaving `project` unset too doesn't mean
    untracked -- there's no such mode -- just no project-name segment.

    Every resolution lands in job.json -- no per-halfset or per-epoch file.
    The two halfsets reconstruct in separate worker processes, so neither
    holds the other's volume and neither can compute a half-map FSC alone.
    Whichever finishes an epoch second reads its sibling's volume off the
    shared run directory and computes the pair, accumulating in memory
    rather than writing anything -- each worker reports back to the
    orchestrator through a `multiprocessing.Queue`, once, when it exits, and
    the orchestrator folds both into the one `job.json` its `Job` already
    owns. ``job.json`` is the only JSON this run produces.

    A run with neither reference maps nor a mask still succeeds. The
    half-map FSC needs no ground truth at all -- it correlates halfset A
    against halfset B -- so it is still recorded. Map-to-model needs a
    reference and is simply absent. Nothing raises: `fsc_ref=None` and no
    mask is an ordinary run, not a misconfiguration.
    """
    cs_file, mrc_file = real_particle_data
    output_dir = tmp_path / "out"
    config = _config(cs_file, mrc_file, output_dir)
    assert config.halfset == "gold"  # exactly what's under test: no override
    assert config.fsc_ref is None and config.fsc_mask is None

    run_reconstruction(config)

    job_dir = output_dir / "reconstructions" / "J001"
    assert (job_dir / "volume_A.mrc").exists()
    assert (job_dir / "volume_B.mrc").exists()
    assert (job_dir / "fsc_gold_standard.png").exists()
    assert [p.name for p in job_dir.glob("*.json")] == ["job.json"]
    assert not list((job_dir / "epochs").glob("*.json"))

    job = json.loads((job_dir / "job.json").read_text())
    assert job["project"] is None
    # Drawn when unset, and recorded so that the run can be repeated.
    assert isinstance(job["params"]["seed"], int)
    assert "resolution_gold_standard" in job["params"]

    results = job["params"]["results"]
    assert results["A"]["metrics"]
    assert results["B"]["metrics"]

    epochs = results["epochs"]
    assert epochs, "no per-epoch resolutions recorded"
    for entry in epochs:
        assert entry["resolution_gold_standard"]
        assert entry["computed_by_halfset"] in ("A", "B")
        figure = job_dir / "epochs" / f"fsc_halfmap_{entry['epoch']:03d}.png"
        # The claim file is created empty, so existence alone proves nothing.
        assert figure.stat().st_size > 0

    half = [e for e in epochs if "resolution_gold_standard" in e]
    assert half, "half-map FSC needs no reference and should still be recorded"
    for entry in half:
        assert entry["resolution_gold_standard"]
        # No mask supplied, so no masked number -- recorded as null, not absent.
        assert entry["resolution_gold_standard_masked"] is None

    assert not [e for e in epochs if "resolution_map_to_model" in e], (
        "no reference => no map-to-model"
    )

    # The default solver follows the Adam epochs with the converged solve:
    # the Adam maps are kept beside the filtered and unfiltered minimisers,
    # and its record joins job.json rather than a file of its own.
    for h in "AB":
        for name in (f"volume_{h}_adam.mrc", f"volume_{h}_filtered.mrc"):
            assert (job_dir / name).exists()
        assert len(results["converged"][h]["iterations"]) >= 1
    assert (job_dir / "fsc_gold_standard_adam.png").exists()
    assert (job_dir / "mask_auto.mrc").exists()
    prior = results["converged"]["prior"]
    assert prior["mask"] == "auto"
    # The final half-map FSC is also reported inside the mask the prior used.
    assert job["params"]["resolution_gold_standard_mask"] == "auto"
    assert job["params"]["resolution_gold_standard_masked"]
    # ... and its noise-substituted ("corrected") counterpart, the check
    # that the mask does not correlate the halves by itself.
    assert job["params"]["resolution_gold_standard_corrected"]
    assert "too_tight" in job["params"]["mask_check"]
    # One SSNR per Fourier shell of the binned (bin_factor=4) test-run box.
    assert len(prior["ssnr"]) == _BOX // 4 // 2 + 1


@pytest.mark.parametrize("test_run", [False, True])
def test_a_mask_off_the_grid_warns_unless_binning_explains_it(
    tmp_path: Path, test_run: bool
) -> None:
    """A mask on another grid is replaced, which changes the prior and the
    masked resolution, so it warns -- except in a test run, whose binning
    leaves a full-size mask mismatched by design."""
    import warnings

    from specter.pipelines._reconstruct import _user_mask

    path = tmp_path / "mask.mrc"
    with mrcfile.new(str(path)) as m:
        m.set_data(np.ones((_BOX, _BOX, _BOX), dtype=np.float32))
    config = dataclasses.replace(
        ReconstructionConfig(cs_path="x.cs", images_path="x.mrcs", dose=40.0),
        fsc_mask=str(path),
        test_run=test_run,
    )
    assert _user_mask(config, (_BOX,) * 3) is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _user_mask(config, (_BOX // 4,) * 3) is None
    assert len(caught) == (0 if test_run else 1)


def _job_params(job_dir: Path) -> dict[str, Any]:
    return json.loads((job_dir / "job.json").read_text())["params"]


def _fsc_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    """A reference volume and a mask, sized to match the binned test run."""
    rng = np.random.default_rng(1)
    ref = tmp_path / "ref.mrc"
    mask = tmp_path / "mask.mrc"
    with mrcfile.new(str(ref), overwrite=True) as m:
        m.set_data(rng.normal(size=(_BOX, _BOX, _BOX)).astype(np.float32))
    with mrcfile.new(str(mask), overwrite=True) as m:
        m.set_data((rng.random((_BOX, _BOX, _BOX)) > 0.3).astype(np.float32))
    return ref, mask


def test_all_four_resolutions_recorded_when_refs_given(
    real_particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """With a reference and a mask, every resolution is recorded.

    Four numbers: map-to-model and gold-standard half-map, each masked and
    unmasked. The masked ones cannot be read off the figures -- both plot
    helpers return the *unmasked* resolution even when drawing a masked
    curve -- so they come from their own `resolution_between` calls.
    """
    cs_file, mrc_file = real_particle_data
    ref, mask = _fsc_fixtures(tmp_path)
    output_dir = tmp_path / "out"
    config = _config(cs_file, mrc_file, output_dir)
    config.fsc_ref = str(ref)
    config.fsc_mask = str(mask)
    # Not a test_run: that bins the volume without binning the reference or
    # mask, so the masked numbers would be skipped by design (see _mask_for).
    config.test_run = False
    config.epochs = 1

    run_reconstruction(config)

    job_dir = output_dir / "reconstructions" / "J001"
    entries = _job_params(job_dir)["results"]["epochs"]

    half = [e for e in entries if "resolution_gold_standard" in e]
    assert half, entries
    for entry in half:
        assert entry["resolution_gold_standard"]
        assert entry["resolution_gold_standard_masked"]

    m2m = [e for e in entries if "resolution_map_to_model" in e]
    assert m2m, entries
    for entry in m2m:
        assert entry["resolution_map_to_model"]
        assert entry["resolution_map_to_model_masked"]


def test_reference_without_mask_records_only_unmasked(
    real_particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """A reference but no mask: unmasked numbers only, still no failure."""
    cs_file, mrc_file = real_particle_data
    ref, _ = _fsc_fixtures(tmp_path)
    output_dir = tmp_path / "out"
    config = _config(cs_file, mrc_file, output_dir)
    config.fsc_ref = str(ref)
    # Full-size run: a test_run bins the volume below the reference, which
    # _mask_for/the fsc_ref shape guard would skip for a different reason.
    config.test_run = False
    config.epochs = 1

    run_reconstruction(config)

    job_dir = output_dir / "reconstructions" / "J001"
    entries = _job_params(job_dir)["results"]["epochs"]
    m2m = [e for e in entries if "resolution_map_to_model" in e]
    assert m2m
    for entry in m2m:
        assert entry["resolution_map_to_model"]
        assert entry["resolution_map_to_model_masked"] is None


# ---------------------------------------------------------------------------
# CLI layer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group", ["reconstruct", "ghostbuster"])
def test_cli_reconstruct_particle_help_smoke(group: str) -> None:
    """Both names reach the same command, and each reports itself correctly.

    `specter ghostbuster` is an alias for `specter reconstruct`, built as its
    own group object -- registering one instance under two keys would have
    the usage line name whichever was registered first, whatever the user
    typed.
    """
    result = proc.run(
        [sys.executable, "-m", "specter.cli._cli", group, "particles", "--help"],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0
    assert "--cs_path" in result.stdout
    assert "--test_run" in result.stdout
    assert "--project" in result.stdout
    assert f"specter {group} particle" in result.stdout


def test_cli_reconstruct_particle_reports_a_missing_stack(tmp_path: Path) -> None:
    """A bad path fails fast, naming the field, rather than deep inside a load."""
    config_path = tmp_path / "reconstruct.toml"
    config_path.write_text(
        f"""
[data]
cs_path = "{tmp_path / "nope.cs"}"
images_path = "{tmp_path / "nope.mrc"}"
dose = 40.0
"""
    )
    result = proc.run(
        [
            sys.executable,
            "-m",
            "specter.cli._cli",
            "reconstruct",
            "particles",
            "--config",
            str(config_path),
        ],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode != 0
    assert "images_path" in result.stderr
    assert "no such file" in result.stderr


# ---------------------------------------------------------------------------
# Gold-standard halfset result collection
# ---------------------------------------------------------------------------


class _Proc:
    def __init__(self, alive: bool) -> None:
        self._alive = alive

    def is_alive(self) -> bool:
        return self._alive


class _EmptyThenResult:
    """A queue that is empty on the first poll and holds ``item`` on the second."""

    def __init__(self, item: tuple[str, dict[str, Any]]) -> None:
        self._item = item
        self._polls = 0

    def get(self, timeout: float | None = None) -> tuple[str, dict[str, Any]]:
        self._polls += 1
        if self._polls == 1:
            raise queue.Empty
        return self._item

    def get_nowait(self) -> tuple[str, dict[str, Any]]:
        raise queue.Empty


def test_collect_waits_for_a_live_worker_after_its_sibling_finished() -> None:
    """One queue serves both halfsets, so the first result to arrive may be
    either. Whether to keep waiting is decided by *every* worker's liveness,
    not by one of them: a gold run whose halfset A finished second used to
    lose its entire summary, because A's sibling had already exited and the
    collector read that as nothing more being owed."""
    still_training, already_done = _Proc(alive=True), _Proc(alive=False)
    q = _EmptyThenResult(("A", {"loss": 2.0}))

    # The first poll comes up empty while halfset A is still training. Asking
    # only `already_done` would give up here and return None.
    result = _collect_halfset_result(
        [still_training, already_done], q, poll_seconds=0.01
    )

    assert result == ("A", {"loss": 2.0})


def test_collect_returns_each_queued_result_once() -> None:
    """Two workers, two results, whichever order they land in."""
    q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
    procs = [_Proc(alive=False), _Proc(alive=False)]
    q.put(("B", {"loss": 1.0}))
    q.put(("A", {"loss": 2.0}))

    collected = dict(
        _collect_halfset_result(procs, q, poll_seconds=0.01) for _ in procs
    )

    assert collected == {"A": {"loss": 2.0}, "B": {"loss": 1.0}}


def test_collect_gives_up_once_every_worker_has_exited() -> None:
    """A worker killed before it ever puts (OOM, an exception in _fit) leaves
    nothing to collect; return None so the caller's exitcode check reports it."""
    q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
    procs = [_Proc(alive=False), _Proc(alive=False)]

    assert _collect_halfset_result(procs, q, poll_seconds=0.01) is None


@pytest.mark.parametrize("halfset", ["gold", "all", "A"])
def test_a_multi_gpu_reconstruction_numbers_its_own_job(
    halfset: str, tmp_path: Path
) -> None:
    """
    No multi-GPU reconstruction needs its job_id pinned: only the fit runs
    once per GPU, so one process opens the Job whatever the halfset.
    """
    for name in ("a.cs", "b.mrc"):
        (tmp_path / name).touch()
    config = ReconstructionConfig(
        cs_path=str(tmp_path / "a.cs"),
        images_path=str(tmp_path / "b.mrc"),
        dose=1,
        halfset=halfset,  # type: ignore[arg-type]
        device="0,1",
    )
    validate_config(config)


def test_a_starfile_reconstructs_to_the_same_map(
    real_particle_data: tuple[Path, Path], tmp_path: Path
) -> None:
    """star_path in place of cs_path: the same particles, so the same volume."""
    from specter.io import convert_csfile_to_starfile

    cs_file, mrc_file = real_particle_data
    star = tmp_path / "particles.star"
    convert_csfile_to_starfile(str(cs_file), str(star), symmetry="C1")
    maps = []
    for name, changes in (
        ("cs", {}),
        ("star", {"cs_path": None, "star_path": str(star)}),
    ):
        config = dataclasses.replace(
            _config(cs_file, mrc_file, tmp_path / name),
            seed=1,
            halfset="all",
            **changes,
        )
        run_reconstruction(config)
        found = tmp_path / name / "reconstructions" / "J001" / "volume.mrc"
        with mrcfile.open(found) as mrc:
            maps.append(mrc.data.copy())
    np.testing.assert_allclose(maps[0], maps[1], atol=1e-3 * np.abs(maps[0]).max())
