from __future__ import annotations

import json
import os
import subprocess as proc
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

from specter.jobs import _job
from specter.jobs._job import Job, _resolve_base_dir
from specter.jobs._database import JobDatabase
from specter.jobs._cli import _short_params


def test_job_id_sequence(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job1:
        first = job1.dir.name
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job2:
        second = job2.dir.name
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job3:
        third = job3.dir.name
    assert first == "J001"
    assert second == "J002"
    assert third == "J003"


def test_job_ids_scoped_per_project(tmp_path: Path) -> None:
    with Job("ghostbuster", project="alpha", base_dir=tmp_path) as job_a:
        pass
    with Job("ghostbuster", project="beta", base_dir=tmp_path) as job_b:
        pass
    assert job_a.dir.name == "J001"
    assert job_b.dir.name == "J001"


def test_job_dir_places_project_before_job_type(tmp_path: Path) -> None:
    """base_dir/project/job_type/J0NN -- project first, so a project's whole
    output can eventually live in one place regardless of which pipeline
    produced each job."""
    with Job("reconstructions", project="apoferritin", base_dir=tmp_path) as job:
        assert job.dir == tmp_path / "apoferritin" / "reconstructions" / "J001"


@pytest.mark.parametrize("project", ["p", None], ids=["project", "no_project"])
def test_job_id_shared_across_job_types_in_one_project(
    tmp_path: Path, project: str | None
) -> None:
    """Numbering is one continuous sequence per project, not restarted per
    job_type -- so two different pipelines sharing a project don't both
    independently claim J001. The same shared-numbering guarantee holds with
    project=None too."""
    with Job("particles", project=project, base_dir=tmp_path) as job1:
        pass
    with Job("reconstructions", project=project, base_dir=tmp_path) as job2:
        pass
    with Job("particles", project=project, base_dir=tmp_path) as job3:
        pass
    assert job1.dir.name == "J001"
    assert job2.dir.name == "J002"
    assert job3.dir.name == "J003"
    assert job2.dir.parent.name == "reconstructions"
    assert job3.dir.parent.name == "particles"


def test_job_project_none_drops_project_segment(tmp_path: Path) -> None:
    """project=None isn't "untracked" -- it's base_dir/job_type/J0NN, the
    implicit default project for whatever base_dir resolves to, skipping
    just the project-name segment."""
    with Job("reconstructions", project=None, base_dir=tmp_path) as job:
        assert job.dir == tmp_path / "reconstructions" / "J001"
    data = json.loads((job.dir / "job.json").read_text())
    assert data["project"] is None


def test_resolve_base_dir_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPECTER_JOBS_DIR", str(tmp_path))
    assert _resolve_base_dir(None) == tmp_path


def test_resolve_base_dir_raises_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import specter.jobs._job as _job_module

    monkeypatch.delenv("SPECTER_JOBS_DIR", raising=False)
    original = _job_module._SESSION_BASE_DIR
    _job_module._SESSION_BASE_DIR = None
    try:
        with pytest.raises(RuntimeError, match="No job output directory"):
            _resolve_base_dir(None)
    finally:
        _job_module._SESSION_BASE_DIR = original


def test_resolve_base_dir_from_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import specter.jobs._job as _job_module
    import specter.jobs as jobs

    monkeypatch.delenv("SPECTER_JOBS_DIR", raising=False)
    original = _job_module._SESSION_BASE_DIR
    try:
        jobs.base_directory(tmp_path)
        assert _resolve_base_dir(None) == tmp_path
    finally:
        _job_module._SESSION_BASE_DIR = original


def test_job_dir_raises_outside_context(tmp_path: Path) -> None:
    job = Job("ghostbuster", project="p", base_dir=tmp_path)
    with pytest.raises(RuntimeError, match="not been entered"):
        _ = job.dir


# ---------------------------------------------------------------------------
# Task 2: job.json status tracking
# ---------------------------------------------------------------------------


def test_job_writes_json_on_enter(tmp_path: Path) -> None:
    with Job("tilt-series", project="p", base_dir=tmp_path) as job:
        data = json.loads((job.dir / "job.json").read_text())
        assert data["id"] == "J001"
        assert data["type"] == "tilt-series"
        assert data["project"] == "p"
        assert data["status"] == "running"
        assert "created_at" in data
        assert "specter_version" in data
        assert "specter_commit" in data
        assert data["params"] == {}


def _commit_all(repo: Path) -> str:
    """Commit everything in ``repo``, creating it if needed; the short hash."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
    proc.run([*git, "init", "-q"], check=True)
    proc.run([*git, "add", "-A"], check=True)
    proc.run([*git, "commit", "-q", "--no-verify", "-m", "x"], check=True)
    head = proc.run(
        [*git, "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return head.stdout.strip()


def test_commit_is_the_packages_not_the_launch_directorys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorded commit comes from the checkout holding the package, even
    when the run is launched inside another repository."""
    package = tmp_path / "checkout" / "src" / "specter"
    (package / "jobs").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "jobs" / "_job.py").write_text("")
    monkeypatch.setattr(_job, "__file__", str(package / "jobs" / "_job.py"))

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.txt").write_text("a")
    other = _commit_all(elsewhere)
    monkeypatch.chdir(elsewhere)
    assert _job._get_git_commit() == "unknown"  # the package is in no checkout

    commit = _commit_all(tmp_path / "checkout")
    assert commit != other
    assert _job._get_git_commit() == commit

    (package / "__init__.py").write_text("x = 1\n")
    assert _job._get_git_commit() == f"{commit}-dirty"


def test_job_status_complete(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        pass
    data = json.loads((job.dir / "job.json").read_text())
    assert data["status"] == "complete"
    assert "completed_at" in data


def test_job_status_failed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="boom"):
        with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
            raise ValueError("boom")
    data = json.loads((job.dir / "job.json").read_text())
    assert data["status"] == "failed"
    assert data["error"] == "boom"
    assert "completed_at" in data


# ---------------------------------------------------------------------------
# Task 3: job.create() parameter capture and run_dir injection
# ---------------------------------------------------------------------------


class _DummyClass:
    """Minimal class for testing job.create() parameter capture."""

    def __init__(
        self,
        name: str,
        value: float = 1.0,
        flag: bool = False,
        run_dir: Path | None = None,
    ) -> None:
        self.name = name
        self.value = value
        self.flag = flag
        self.run_dir = run_dir


class _NoRunDir:
    def __init__(self, x: int = 42) -> None:
        self.x = x


def test_job_create_captures_args_and_injects_run_dir(tmp_path: Path) -> None:
    """Explicit arguments and unpassed defaults are both logged; run_dir is
    injected into the instance but kept out of the logged params."""
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        explicit = job.create(_DummyClass, "hello", value=3.14)
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["name"] == "hello"
    assert data["params"]["value"] == 3.14
    assert explicit.run_dir == job.dir
    assert "run_dir" not in data["params"]

    with Job("dummy", project="p", base_dir=tmp_path) as job:
        obj = job.create(_DummyClass, "hello")
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["flag"] is False
    assert data["params"]["value"] == 1.0
    assert obj.run_dir == job.dir
    assert "run_dir" not in data["params"]


def test_job_create_no_run_dir_class(tmp_path: Path) -> None:
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        obj = job.create(_NoRunDir, x=7)
    assert obj.x == 7
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["x"] == 7


def test_job_create_tensor_summary(tmp_path: Path) -> None:
    class _WithTensor:
        def __init__(self, volume: torch.Tensor, lr: float = 0.1) -> None:
            self.volume = volume
            self.lr = lr

    volume = torch.zeros(32, 32, 32)
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.create(_WithTensor, volume)
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["volume"] == {
        "__type__": "Tensor",
        "shape": [32, 32, 32],
        "dtype": "float32",
    }


# ---------------------------------------------------------------------------
# Task 4: job.log() and job.save()
# ---------------------------------------------------------------------------


def test_job_log_merges(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        job.log({"a": 1})
        job.log({"b": 2})
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["a"] == 1
    assert data["params"]["b"] == 2


def test_job_save_mrc(tmp_path: Path) -> None:
    tensor = torch.ones(8, 8, 8)
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        out = job.save(tensor, "vol.mrc", voxel_size=1.25)
    assert out.exists()
    with mrcfile.open(str(out)) as mrc:
        assert mrc.data.shape == (8, 8, 8)
        assert np.allclose(mrc.data, 1.0)
        assert float(mrc.voxel_size.x) == 1.25


def test_job_save_pt(tmp_path: Path) -> None:
    tensor = torch.arange(12).float()
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        out = job.save(tensor, "data.pt")
    assert out.exists()
    loaded = torch.load(out, weights_only=True)
    assert torch.allclose(loaded, tensor)


def test_job_save_unsupported_format_raises(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        with pytest.raises(ValueError, match="Unsupported format"):
            job.save(torch.ones(4), "output.npy")


def test_job_save_figure(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [4, 5, 6])
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        out = job.save_figure(fig, "plot.png")
    assert out.exists()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 5: JobDatabase — list, get, diff
# ---------------------------------------------------------------------------


def _make_job(tmp_path: Path, project: str | None, job_type: str, params: dict) -> None:  # type: ignore[type-arg]
    with Job(job_type, project=project, base_dir=tmp_path) as job:
        job.log(params)


def test_database_list_all(tmp_path: Path) -> None:
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1})
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.05})
    _make_job(tmp_path, "proj-b", "tilt-series", {"defocus": 1.5})
    db = JobDatabase(base_dir=tmp_path)
    all_jobs = db.list()
    assert len(all_jobs) == 3


def test_database_list_by_project(tmp_path: Path) -> None:
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1})
    _make_job(tmp_path, "proj-b", "tilt-series", {"defocus": 1.5})
    db = JobDatabase(base_dir=tmp_path)
    assert len(db.list(project="proj-a")) == 1
    assert len(db.list(project="proj-b")) == 1


def test_database_get(tmp_path: Path) -> None:
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1})
    db = JobDatabase(base_dir=tmp_path)
    entry = db.get("proj-a", "J001")
    assert entry["id"] == "J001"
    assert entry["params"]["lr"] == 0.1


def test_database_get_missing_raises(tmp_path: Path) -> None:
    db = JobDatabase(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        db.get("proj-a", "J999")


def test_database_get_no_project(tmp_path: Path) -> None:
    with Job("ghostbuster", project=None, base_dir=tmp_path) as job:
        job.log({"lr": 0.1})
    db = JobDatabase(base_dir=tmp_path)
    entry = db.get(None, job.dir.name)
    assert entry["project"] is None
    assert entry["params"]["lr"] == 0.1


def test_database_diff_changed_keys(tmp_path: Path) -> None:
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1, "symmetry": "I1"})
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.05, "symmetry": "I1"})
    db = JobDatabase(base_dir=tmp_path)
    diff = db.diff("proj-a", "J001", "J002")
    assert "lr" in diff
    assert diff["lr"] == (0.1, 0.05)
    assert "symmetry" not in diff


def test_database_diff_missing_key(tmp_path: Path) -> None:
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1})
    _make_job(tmp_path, "proj-a", "ghostbuster", {"lr": 0.1, "new_param": "hello"})
    db = JobDatabase(base_dir=tmp_path)
    diff = db.diff("proj-a", "J001", "J002")
    assert diff["new_param"] == (None, "hello")


# ---------------------------------------------------------------------------
# Task 6: CLI smoke tests — list, show, diff
# ---------------------------------------------------------------------------


def test_short_params_shows_the_first_scalars_and_shortens_paths() -> None:
    params = {"path": "/data/set/p.cs", "nested": {"x": 1}, "b": 2, "c": 3, "d": 4}
    assert _short_params(params, max_items=3) == "path=p.cs  b=2  c=3"


def _run_cli(*args: str, cwd: Path | None = None, **env: str) -> str:
    """Stdout of a successful `specter jobs` call in a wide terminal."""
    result = proc.run(
        [sys.executable, "-m", "specter.jobs._cli", *args],
        capture_output=True,
        encoding="utf-8",
        cwd=cwd,
        env={**os.environ, "COLUMNS": "300", **env},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_cli_list_shows_the_best_resolution_by_default(tmp_path: Path) -> None:
    """The mask-corrected resolution where one was measured, and no column
    at all when no listed job has a resolution."""
    _make_job(tmp_path, "sim", "particles", {"a": 1})
    assert "Resolution" not in _run_cli("list", "--base_dir", str(tmp_path))
    recorded = {"resolution_gold_standard": "3.2 Å"}
    _make_job(tmp_path, "rec", "reconstructions", recorded)
    recorded["resolution_gold_standard_corrected"] = "2.9 Å"
    _make_job(tmp_path, "rec", "reconstructions", recorded)
    out = _run_cli("list", "--base_dir", str(tmp_path))
    assert "3.2 Å (unmasked)" in out
    assert "2.9 Å (corrected)" in out


def test_cli_list_show_reaches_nested_values_and_marks_missing_ones(
    tmp_path: Path,
) -> None:
    _make_job(tmp_path, "p", "reconstructions", {"mask_check": {"gap": 0.93}})
    out = _run_cli("list", "--show", "mask_check.gap,typo", "--base_dir", str(tmp_path))
    row = next(line for line in out.splitlines() if "J001" in line)
    assert [cell.strip() for cell in row.strip("│").split("│")][-2:] == ["0.93", "-"]


def test_cli_finds_the_project_root_from_a_subdirectory(tmp_path: Path) -> None:
    """With no --base_dir or SPECTER_JOBS_DIR, the listing reads the project
    that a tracked run launched from the same place would write to."""
    (tmp_path / ".specter").touch()
    _make_job(tmp_path, "p", "particles", {"a": 1})
    subdir = tmp_path / "analysis"
    subdir.mkdir()
    assert "J001" in _run_cli("list", cwd=subdir, SPECTER_JOBS_DIR="")


def test_database_diff_opens_nested_values(tmp_path: Path) -> None:
    _make_job(tmp_path, "p", "r", {"check": {"gap": 1.0, "same": 2}})
    _make_job(tmp_path, "p", "r", {"check": {"gap": 0.5, "same": 2}})
    diff = JobDatabase(base_dir=tmp_path).diff("p", "J001", "J002")
    assert diff == {"check.gap": (1.0, 0.5)}


def test_cli_diff_counts_the_progress_log_and_prints_it_on_request(
    tmp_path: Path,
) -> None:
    for loss, backend in ((1.25, "legacy"), (1.75, "torch_ctf")):
        half = {"optics": {"backend": backend}, "metrics": {"loss": loss}}
        _make_job(tmp_path, "p", "reconstructions", {"results": {"A": half}})
    args = ("diff", "J001", "J002", "--project", "p", "--base_dir", str(tmp_path))
    out = _run_cli(*args)
    assert "results.A.optics.backend" in out
    assert "metrics" not in out
    assert "1 progress-log values also differ" in out
    assert "results.A.metrics.loss" in _run_cli(*args, "--all")


def test_cli_list_smoke(tmp_path: Path) -> None:
    _make_job(tmp_path, "my-project", "ghostbuster", {"lr": 0.1, "symmetry": "I1"})
    result = proc.run(
        [
            sys.executable,
            "-m",
            "specter.jobs._cli",
            "list",
            "--base-dir",
            str(tmp_path),
        ],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0
    assert "my-project" in result.stdout


@pytest.mark.parametrize("base_dir", [None, "missing"], ids=["unset", "not_a_dir"])
def test_cli_list_without_a_job_directory_is_a_usage_error(
    tmp_path: Path, base_dir: str | None
) -> None:
    """A first `specter jobs list` with no job directory names the fix,
    as a usage error rather than a traceback."""
    args = [sys.executable, "-m", "specter.jobs._cli", "list"]
    if base_dir is not None:
        args += ["--base_dir", str(tmp_path / base_dir)]
    env = {k: v for k, v in os.environ.items() if k != "SPECTER_JOBS_DIR"}
    result = proc.run(args, capture_output=True, encoding="utf-8", env=env)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert "--base_dir" in result.stderr


def test_cli_list_show_smoke(tmp_path: Path) -> None:
    """--show picks specific columns, e.g. a result field the default
    first-4 cut would otherwise miss."""
    _make_job(
        tmp_path,
        "my-project",
        "ghostbuster",
        {"a": 1, "b": 2, "c": 3, "d": 4, "resolution_gold_standard": "3.2 A"},
    )
    result = proc.run(
        [
            sys.executable,
            "-m",
            "specter.jobs._cli",
            "list",
            "--show",
            "resolution_gold_standard",
            "--base-dir",
            str(tmp_path),
        ],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "COLUMNS": "300"},  # wide enough that nothing wraps
    )
    assert result.returncode == 0
    assert "resolution_gold_standard" in result.stdout
    assert "3.2 A" in result.stdout
    assert "J001" in result.stdout


@pytest.mark.parametrize("project", ["my-project", None], ids=["project", "no_project"])
def test_cli_show_smoke(tmp_path: Path, project: str | None) -> None:
    """--project is omittable, for a job created without one."""
    _make_job(tmp_path, project, "ghostbuster", {"lr": 0.1})
    project_args = ["--project", project] if project is not None else []
    result = proc.run(
        [
            sys.executable,
            "-m",
            "specter.jobs._cli",
            "show",
            "J001",
            *project_args,
            "--base-dir",
            str(tmp_path),
        ],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0
    assert "J001" in result.stdout


def test_cli_diff_smoke(tmp_path: Path) -> None:
    _make_job(tmp_path, "my-project", "ghostbuster", {"lr": 0.1})
    _make_job(tmp_path, "my-project", "ghostbuster", {"lr": 0.05})
    result = proc.run(
        [
            sys.executable,
            "-m",
            "specter.jobs._cli",
            "diff",
            "J001",
            "J002",
            "--project",
            "my-project",
            "--base-dir",
            str(tmp_path),
        ],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0
    assert "lr" in result.stdout


# ---------------------------------------------------------------------------
# Task 7: Job resume via job_id
# ---------------------------------------------------------------------------


def test_job_resume_does_not_allocate_new_id(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as _:
        pass  # J001

    with Job("ghostbuster", project="p", base_dir=tmp_path, job_id="J001") as _:
        pass

    # Next new job should be J002, not J003
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job3:
        assert job3.dir.name == "J002"


def test_job_explicit_id_creates_when_missing(tmp_path: Path) -> None:
    # An explicit job_id with no existing job.json creates a fresh job at that
    # exact path, rather than raising — lets callers (e.g. a PBS script) pin a
    # deterministic job_id on the very first invocation.
    with Job("ghostbuster", project="p", base_dir=tmp_path, job_id="J099") as job:
        assert job.dir.name == "J099"
        assert (job.dir / "job.json").exists()
    data = json.loads(
        (tmp_path / "p" / "ghostbuster" / "J099" / "job.json").read_text()
    )
    assert data["status"] == "complete"


def test_job_explicit_id_creates_when_dir_preexists_empty(tmp_path: Path) -> None:
    # Mirrors a shell script pre-creating the job folder with `mkdir -p` before
    # job.json exists.
    (tmp_path / "p" / "ghostbuster").mkdir(parents=True)
    (tmp_path / "p" / "ghostbuster" / "J001").mkdir()
    with Job("ghostbuster", project="p", base_dir=tmp_path, job_id="J001") as job:
        assert job.dir.name == "J001"
        assert (job.dir / "job.json").exists()


def test_job_resume_loads_existing_params(tmp_path: Path) -> None:
    with Job("ghostbuster", project="p", base_dir=tmp_path) as job:
        job.log({"lr": 0.01})

    with Job("ghostbuster", project="p", base_dir=tmp_path, job_id="J001") as job:
        data = json.loads((job.dir / "job.json").read_text())
        assert data["params"]["lr"] == 0.01


# ---------------------------------------------------------------------------
# Task 8: job.create() param exclusion and resume validation
# ---------------------------------------------------------------------------


class _ExcludeClass:
    _job_log_exclude: tuple[str, ...] = ("secret",)

    def __init__(self, name: str, secret: str = "hidden") -> None:
        self.name = name
        self.secret = secret


def test_job_create_excludes_marked_params(tmp_path: Path) -> None:
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.create(_ExcludeClass, "hello", secret="password")
    data = json.loads((job.dir / "job.json").read_text())
    assert "secret" not in data["params"]
    assert data["params"]["name"] == "hello"


def test_job_resume_create_matching_params_ok(tmp_path: Path) -> None:
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.create(_DummyClass, "hello", value=3.14)

    # Same params — should not raise
    with Job("dummy", project="p", base_dir=tmp_path, job_id="J001") as job:
        job.create(_DummyClass, "hello", value=3.14)


def test_job_resume_create_mismatched_params_raises(tmp_path: Path) -> None:
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.create(_DummyClass, "hello", value=3.14)

    with pytest.raises(ValueError, match="value"):
        with Job("dummy", project="p", base_dir=tmp_path, job_id="J001") as job:
            job.create(_DummyClass, "hello", value=99.0)


def test_job_resume_excluded_param_difference_not_checked(tmp_path: Path) -> None:
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.create(_ExcludeClass, "hello", secret="password1")

    # Different secret — should not raise because secret is excluded
    with Job("dummy", project="p", base_dir=tmp_path, job_id="J001") as job:
        job.create(_ExcludeClass, "hello", secret="password2")


def test_job_resume_create_ignores_extra_logged_keys(tmp_path: Path) -> None:
    """A key added via log() that create()'s introspection never produces
    (e.g. an orchestration field the constructor doesn't take) must not read
    as a permanent mismatch on every future create() -- it was never
    something this constructor's params could agree or disagree with."""
    with Job("dummy", project="p", base_dir=tmp_path) as job:
        job.log({"device": "cpu"})
        job.create(_DummyClass, "hello", value=3.14)

    # device isn't a _DummyClass constructor arg, so create()'s own
    # introspection never sees it -- resuming must not raise over it.
    with Job("dummy", project="p", base_dir=tmp_path, job_id="J001") as job:
        job.create(_DummyClass, "hello", value=3.14)
    data = json.loads((job.dir / "job.json").read_text())
    assert data["params"]["device"] == "cpu"


def test_pipelines_do_not_leak_the_session_base_dir(tmp_path, monkeypatch):
    """Running a tracked pipeline must not set the process-global base dir.

    `jobs.base_directory()` is the notebook-facing session setter. Pipelines
    used to call it to hand their root a few frames down and never restored
    it, so afterwards every bare `Job()` in the same interpreter -- a second
    pipeline, a notebook cell, the next test -- silently inherited that run's
    root instead of $SPECTER_JOBS_DIR. They pass `base_dir=` explicitly now.
    """
    import specter.jobs as jobs
    import specter.jobs._job as _job_module
    from specter.pipelines._common import _tracked_output_dir

    monkeypatch.setattr(_job_module, "_SESSION_BASE_DIR", None)

    import dataclasses as _dc

    @_dc.dataclass
    class _Config:
        project: str = "leak-check"
        job_id: str | None = None
        output_dir: str = str(tmp_path)
        output_dir: str = str(tmp_path / "unused")

    with _tracked_output_dir(_Config(), "particles") as run_dir:
        assert Path(run_dir).exists()

    assert _job_module._SESSION_BASE_DIR is None, (
        "a pipeline set the session base dir and left it set"
    )
    # and the job really did land under the root it was given
    assert str(tmp_path) in run_dir
    assert jobs.base_directory is not None  # still exported for notebook use


def test_serialize_value_keeps_scalar_tensor_values() -> None:
    """A 0-dim tensor is a scalar hyperparameter; record the number.

    Summarising it as shape/dtype would write `{"shape": [], "dtype":
    "float32"}` into job.json and discard the one thing a reader wants.
    """
    import torch

    from specter.jobs._job import _serialize_value

    assert _serialize_value(torch.tensor(0.5)) == 0.5
    assert _serialize_value(torch.tensor(3)) == 3
    # Anything with a shape keeps the summary, so a volume never lands in
    # job.json as a nested list.
    assert _serialize_value(torch.zeros(256, 256)) == {
        "__type__": "Tensor",
        "shape": [256, 256],
        "dtype": "float32",
    }


def test_serialize_value_leaves_no_tensors_anywhere() -> None:
    """The invariant the gold-standard worker's queue depends on.

    `Reconstructor.results_summary()` can hold a tensor (defocus_offset),
    and torch reduces a tensor for IPC by passing a file descriptor the
    sending process must outlive. The worker exits right after put(), so a
    surviving tensor makes the orchestrator's get() race the worker's exit
    and intermittently raise ConnectionResetError. Nothing tensor-shaped may
    come out of this function.
    """
    import torch

    from specter.jobs._job import _serialize_value

    payload = _serialize_value(
        {
            "defocus_offset": torch.tensor(0.0),
            "metrics": {"loss": [torch.tensor(1.0), 2.0]},
            "resolutions": [{"masked": torch.tensor(8.5)}],
            "nested": ([torch.zeros(3)], {"deep": torch.tensor(1)}),
        }
    )

    def _tensors(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, dict):
            return [t for v in obj.values() for t in _tensors(v)]
        if isinstance(obj, (list, tuple)):
            return [t for v in obj for t in _tensors(v)]
        return []

    assert _tensors(payload) == []
    json.dumps(payload)  # must not raise
