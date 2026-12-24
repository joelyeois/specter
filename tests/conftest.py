"""Shared pytest configuration for the specter test suite.

Configured here: intra-op thread limiting under ``pytest-xdist`` (see
:func:`_limit_threads_under_xdist` for why it is conditional rather than
unconditional), glibc heap retention (see :func:`_retain_freed_heap`),
per-test resetting of the warn-once flags (see
:func:`reset_warn_once_flags`), and the box-phantom volumes and
golden-fixture helper several test modules share.

``torch`` is imported inside the fixtures rather than at module level so the
thread cap is in place before torch is first imported.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import torch

# A developer's own job tree must neither receive the suite's runs nor change
# the defaults it asserts.
os.environ.pop("SPECTER_JOBS_DIR", None)

FIXTURE_DIR = Path(__file__).parent / "test_data"

# Threads per xdist worker. Tuned against the ``-n 32`` in pyproject.toml's
# addopts: 32 x 4 = 128, this host's core count. Measured on the full suite,
# 2 threads gives 3:13 and 8 gives 2:58 for ~38% more CPU, so 4 is both the
# fastest and the cheapest of the three.
_THREADS_PER_WORKER = "4"


def _limit_threads_under_xdist() -> None:
    """
    Cap PyTorch/OpenMP intra-op threads when running as an xdist worker.

    torch sizes its intra-op thread pool from the core count of the whole
    machine, so on a many-core host every worker process independently tries
    to use all cores. With ``-n 32`` that is 32 pools competing for the same
    cores, and the suite spends most of its time in the kernel scheduling
    threads rather than doing work.

    Capping is deliberately conditional on being under xdist. The tests are
    genuinely helped by intra-op parallelism when they have the machine to
    themselves: a serial run of ``tests/test_tomogram_generator.py`` takes
    ~3.5 min with the default thread count and ~7.5 min capped at 2. Only
    once the parallelism has been moved up to the process level does capping
    become a win. Applying it unconditionally would make a serial run
    (``-n 0``, which unsets ``PYTEST_XDIST_WORKER``) roughly twice as slow.

    The environment variables must be set before torch is imported, which is
    why this runs at conftest import time rather than from a fixture or a
    session hook.
    """
    if "PYTEST_XDIST_WORKER" not in os.environ:
        return

    # setdefault so an explicit OMP_NUM_THREADS from the caller still wins.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, _THREADS_PER_WORKER)


_limit_threads_under_xdist()


# glibc mallopt parameters (malloc.h) and the environment spellings that set
# them in a process's own malloc initialisation.
_M_TRIM_THRESHOLD, _M_TOP_PAD, _M_MMAP_MAX = -1, -2, -4
_HEAP_RETENTION = {
    "MALLOC_MMAP_MAX_": (_M_MMAP_MAX, 0),
    "MALLOC_TRIM_THRESHOLD_": (_M_TRIM_THRESHOLD, 64 << 30),
    "MALLOC_TOP_PAD_": (_M_TOP_PAD, 1 << 30),
}


def _retain_freed_heap() -> None:
    """
    Keep freed memory in glibc's heap instead of handing it back to the kernel.

    By default glibc serves every allocation above a few MB (most tensors
    here) with its own ``mmap`` and ``munmap``s it on free, so the next
    tensor of that size page-faults in freshly zeroed pages. The tests
    allocate and drop large volumes constantly, and that zeroing was nearly
    half the suite's CPU time (system 3,800 s against user 4,600 s). Serving
    everything from a heap that is never trimmed lets freed pages be reused:
    the full suite's system time fell to ~230 s and its total CPU by 37%.
    Measured with 4 threads, alone: the gold-bead MIP test 45.0 -> 31.7 s
    (system 45 -> 7 s), a filament tomogram test 40.8 -> 29.1 s (35 -> 2 s),
    peak RSS 9.1 -> 10.4 GB. The cost is that a worker keeps its high-water
    mark until it exits.

    This process's malloc is already initialised, so it is configured with
    ``mallopt``; the environment variables cover the subprocesses tests
    spawn. Linux/glibc only, and a no-op elsewhere.
    """
    import ctypes
    import ctypes.util

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        mallopt = libc.mallopt
    except (OSError, AttributeError):
        return
    for var, (param, value) in _HEAP_RETENTION.items():
        os.environ.setdefault(var, str(value))
        mallopt(param, int(os.environ[var]))


_retain_freed_heap()


@pytest.fixture(autouse=True)
def reset_warn_once_flags():
    """
    Clear specter's warn-once flags before each test.

    Two warnings are suppressed after their first occurrence in a process --
    the missing-monomer-library one (`specter.pdb`) and the Peng-fallback one
    (`specter.potential._potential_builder`) -- because both report an
    environment- or run-level fact that a job rendering many structures would
    otherwise repeat dozens of times.

    Process-level state is test-order-dependent state: whichever test happens
    to run first consumes the single warning, and a `pytest.warns` in any
    later test in the same xdist worker fails for a reason that has nothing
    to do with the code under test. Resetting per test makes each one see a
    fresh process, which is what it is actually asserting about.
    """
    import specter.pdb as pdb_module
    import specter.potential._potential_builder as potential_builder_module

    pdb_module._monomer_library_warned = False
    potential_builder_module._peng_fallback_warned = False
    yield


def _box_phantom(n: int, lo: int, hi: int):
    """A ``(n, n, n)`` zero volume with a ``[lo:hi]`` cube of 50 V in it."""
    import torch

    volume = torch.zeros(n, n, n)
    volume[lo:hi, lo:hi, lo:hi] = 50.0
    return volume


@pytest.fixture
def small_volume():
    """3D cubic volume (32, 32, 32) with a box phantom."""
    return _box_phantom(32, 12, 20)


@pytest.fixture
def small_volume_4d(small_volume):
    """4D cubic volume (1, 32, 32, 32) as returned by MicrographSpecimenGenerator."""
    return small_volume.unsqueeze(0)


@pytest.fixture
def tiny_volume():
    """3D cubic volume (16, 16, 16) with a box phantom, for reconstruction tests."""
    return _box_phantom(16, 4, 12)


@pytest.fixture
def save_or_compare():
    """
    Compare a tensor against its committed ``tests/test_data/<name>.pt``
    reference. Missing references fail; regeneration must be an explicit,
    reviewed step after an intentional output change: run the affected tests
    with ``SPECTER_REGENERATE_GOLDEN=1 -s`` to rewrite the references, read
    the printed relative change for each, and commit the ``.pt`` files with
    the change that moved them.
    """
    import torch

    def _save_or_compare(name: str, tensor) -> None:
        path = FIXTURE_DIR / f"{name}.pt"
        if os.environ.get("SPECTER_REGENERATE_GOLDEN") == "1":
            # The explicit regeneration step: rewrite the reference from the
            # current output and report how far it moved, so the change can
            # be reviewed against the intent before the new file is committed.
            new = tensor.detach().cpu()
            if path.is_file():
                old = torch.load(path, weights_only=True).float()
                scale = old.abs().max().clamp_min(1e-12)
                print(
                    f"[golden] {name}: max |new - old| / max |old| = "
                    f"{float((new.float() - old).abs().max() / scale):.3e}"
                )
            torch.save(new, path)
            return
        assert path.is_file(), f"Missing golden reference: {path}"
        expected = torch.load(path, weights_only=True)
        torch.testing.assert_close(
            tensor.detach().cpu().float(),
            expected.float(),
            atol=1e-4,
            rtol=1e-5,
            msg=f"Regression failure for '{name}'; review the output before regenerating.",
        )

    return _save_or_compare


# ---------------------------------------------------------------------------
# Plain helpers shared by several test modules (`from conftest import ...`)
# ---------------------------------------------------------------------------


def seeded(seed: int) -> torch.Generator:
    """A CPU generator seeded with ``seed``."""
    import torch

    return torch.Generator().manual_seed(seed)


def blob(n_atoms: int = 400, radius: float = 20.0, seed: int = 0) -> torch.Tensor:
    """A compact random point cloud standing in for a small globular protein."""
    import torch

    g = seeded(seed)
    v = torch.randn(n_atoms, 3, generator=g)
    v = v / v.norm(dim=1, keepdim=True)
    r = radius * torch.rand(n_atoms, 1, generator=g) ** (1 / 3)
    coords = v * r
    return coords - coords.mean(0)


@pytest.fixture
def no_monomer_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide ``$CLIBD_MON`` for a test whose premise is the no-library parse.

    A structure parsed without an explicit ``monomer_library_path`` falls
    back to ``$CLIBD_MON``, so on a machine that exports one (a venv ``.pth``
    hook, a shell profile) the "plain" parse silently becomes the typed,
    hydrogen-completed one.
    """
    monkeypatch.delenv("CLIBD_MON", raising=False)


def monomer_library() -> str | None:
    """The Monomer Library directory, from ``$CLIBD_MON`` or the sffit
    checkout, or None when neither is present (tests needing one skip)."""
    env = os.environ.get("CLIBD_MON")
    if env and Path(env).is_dir():
        return env
    bundled = Path.home() / "sffit" / "monomers"
    return str(bundled) if bundled.is_dir() else None


def fit_one_epoch(
    model: torch.nn.Module,
    images: torch.Tensor,
    batch_size: int | None = None,
    max_epochs: int = 1,
) -> None:
    """Train ``model`` on ``images`` (indexed in order) on the CPU, quietly."""
    import torch

    from specter.ghostbuster import fit

    idx = torch.arange(len(images))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(images, idx),
        batch_size=len(images) if batch_size is None else batch_size,
    )
    fit(model, loader, max_epochs=max_epochs, device="cpu", progress=False)


def fake_cryosparc_dataset(n: int, pixel_size: float = 1.5) -> type:
    """
    A stand-in for ``cryosparc.dataset.Dataset`` whose ``load`` returns ``n``
    synthetic particles at ``pixel_size`` with every column
    `extract_parameters_from_csfile` reads, plus the uid/blob columns that
    address each particle's image. Patch it over
    ``specter.io._cryosparc.Dataset``.
    """
    import numpy as np

    class FakeDataset(dict):
        @classmethod
        def load(cls, csfile_path: str) -> "FakeDataset":
            dtype = np.float32
            rng = np.random.default_rng(0)
            return cls(
                {
                    # A real particle .cs carries the address of each row's
                    # image, and a uid joining it to its sibling files. Here the
                    # stack is in row order, which is what blob/idx records.
                    "uid": np.arange(n, dtype=np.uint64),
                    "blob/path": np.array(["J1/particles.mrcs"] * n),
                    "blob/idx": np.arange(n, dtype=np.int64),
                    "alignments3D/shift": rng.normal(size=(n, 2)).astype(dtype),
                    "alignments3D/psize_A": np.full(n, pixel_size, dtype=dtype),
                    "ctf/cs_mm": np.full(n, 2.7, dtype=dtype),
                    "ctf/df_angle_rad": rng.normal(size=n).astype(dtype),
                    "ctf/df1_A": (rng.normal(size=n) + 10000).astype(dtype),
                    "ctf/df2_A": (rng.normal(size=n) + 10000).astype(dtype),
                    "ctf/amp_contrast": np.full(n, 0.1, dtype=dtype),
                    "ctf/accel_kv": np.full(n, 300.0, dtype=dtype),
                    "alignments3D/pose": rng.normal(size=(n, 3)).astype(dtype),
                    "alignments3D/split": np.array([0, 1] * ((n + 1) // 2))[:n],
                    "ctf/tilt_A": np.zeros((n, 2), dtype=dtype),
                    "ctf/phase_shift_rad": np.zeros(n, dtype=dtype),
                    "ctf/shift_A": np.zeros((n, 2), dtype=dtype),
                    "ctf/trefoil_A": np.zeros((n, 2), dtype=dtype),
                    "ctf/tetra_A": np.zeros((n, 4), dtype=dtype),
                    "alignments3D/alpha": np.ones(n, dtype=dtype),
                    "ctf/anisomag": np.zeros((n, 4), dtype=dtype),
                }
            )

    return FakeDataset
