"""Shared helpers for `specter.pipelines` modules: output-directory and job
resolution, the host-side image stack, the microscope after the specimen,
and exit-wave output."""

from __future__ import annotations

import multiprocessing
import os
import queue
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator

import torch

import specter
from specter.arrays import center_crop
from specter.progress import console, format_elapsed, track
from specter.config import (
    default_output_dir,
    ensure_project_root,
    find_specter_project_root,
)
from specter.options import IceModel
from specter.settings import (
    Camera,
    Envelopes,
    LaserPhasePlate,
    Optics,
    bundle_from_config,
)

if TYPE_CHECKING:
    from specter.imaging import CTF, ExitWave, Exposure, Image


@dataclass(frozen=True)
class _Microscope:
    """
    The instrument after the specimen, as a simulate pipeline's config sets it:
    the lens (`apply_ctf`), its focal spread (`intensity`) and the camera
    (`detect`), run in that order on each exit wave.

    Attributes
    ----------
    envelopes : Envelopes
        The coherence and dose-envelope settings, Cc among them.
    camera : Camera
        The detector, its noise and pixel size.
    bfactor : float or None
        The envelope's B-factor, in A^2.
    optics : Optics
        The transfer-function engine and the phase plate: ideal, Volta (with
        its cut-on) or laser (with its settings), checked on construction.
    """

    envelopes: Envelopes
    camera: Camera
    bfactor: float | None
    optics: Optics = Optics()

    @classmethod
    def from_config(cls, config: Any, **camera: Any) -> _Microscope:
        """
        Read the lens and camera from `config`.

        Parameters
        ----------
        config : Any
            A particle, micrograph or tilt-series config.
        **camera
            `Camera` fields the config spells differently (``n_frames``).
        """
        optics = Optics(
            aberration_backend=getattr(config, "aberration_backend", "torch_ctf"),
            lpp_params=bundle_from_config(
                LaserPhasePlate, config, prefix="lpp_"
            ).lpp_params(),
            phase_plate=getattr(config, "phase_plate", "ideal"),
            phase_plate_cuton=getattr(config, "phase_plate_cuton", None),
        )
        return cls(
            envelopes=bundle_from_config(Envelopes, config),
            camera=bundle_from_config(Camera, config, **camera),
            bfactor=config.bfactor,
            optics=optics,
        )

    @property
    def damage_on_lens(self) -> bool:
        """Whether dose damage is an envelope on the transfer function."""
        return bool(
            self.envelopes.dose_envelope
            and self.envelopes.dose_envelope_target == "transfer_function"
        )

    @property
    def damages_specimen(self) -> bool:
        """Whether dose damage is applied to the specimen's potential instead."""
        return bool(
            self.envelopes.dose_envelope
            and self.envelopes.dose_envelope_target == "specimen"
        )

    def image(
        self,
        waves: ExitWave,
        ctf: CTF,
        exposure: Exposure,
        *,
        coincidence_radius: torch.Tensor | float,
        seed: int | None,
        anisomag: torch.Tensor | None = None,
    ) -> Image:
        """
        Detected counts of `waves` under `ctf` and `exposure`.

        Parameters
        ----------
        waves : ExitWave
            The exit waves, one per image.
        ctf, exposure : CTF, Exposure
            Each image's, matched to `waves` by position.
        coincidence_radius : torch.Tensor or float
            Per image, or one for all.
        seed : int or None
            The run's seed; each image's noise comes from it and the image's id.
        anisomag : torch.Tensor, optional
            Per-image anisotropic magnification matrices.

        Returns
        -------
        Image
        """
        envelopes, camera, optics = self.envelopes, self.camera, self.optics
        return (
            waves.apply_ctf(
                ctf,
                bfactor=self.bfactor,
                convergence_angle=envelopes.convergence_angle,
                dose_envelope=exposure if self.damage_on_lens else None,
                backend=optics.aberration_backend,
                lpp_params=optics.lpp_params,
                phase_plate=optics.phase_plate,
                phase_plate_cuton=optics.phase_plate_cuton,
            )
            .intensity(
                cc=envelopes.cc or None,
                energy_spread=envelopes.energy_spread,
                deltaV_V=envelopes.deltaV_V,
                deltaI_I=envelopes.deltaI_I,
                temporal_coherence=envelopes.temporal_coherence,
            )
            .detect(
                exposure,
                detector=camera.detector_model,
                noise=camera.noise_model,
                coincidence_radius=coincidence_radius,
                anisomag=anisomag,
                detector_pixel_size=camera.detector_pixel_size,
                seed=seed,
            )
        )


def is_tracked(config: Any) -> bool:
    """Whether a config opts into `specter.jobs` tracking (`project` or `job_id` set)."""
    return config.project is not None or config.job_id is not None


def resolve_output_dir(
    config: Any, job_type: str, *, create: bool = False, tracked: bool | None = None
) -> str:
    """
    Resolve ``config.output_dir`` -- the single directory a run writes under.

    There is one output path field, not one per layout, so that a user has
    exactly one folder to point specter at. What that folder *means* follows
    from whether the run is tracked, which the user has already decided by
    setting (or not setting) ``project``/``job_id``:

    ==========  =================  ================================================
    output_dir  untracked          tracked
    ==========  =================  ================================================
    unset       ``<job_type>/``    ``$SPECTER_JOBS_DIR``, else ``<project root>``
    set         used verbatim      the job tree's root
    ==========  =================  ================================================

    Untracked, it is the leaf directory the files land in. Tracked, it is
    the root a ``[project/]<job_type>/J00N/`` tree grows under, so turning
    on ``--project`` organises output *within* the folder the user chose
    rather than relocating it somewhere else.

    The unset defaults differ because the tracked layout supplies its own
    ``<job_type>`` segment: defaulting both to ``<job_type>/`` would yield
    ``tomograms/tomograms/J001``. This is also why ``output_dir`` defaults
    to ``None`` on every config rather than to a baked-in string -- the
    default is not knowable until tracking is.

    Parameters
    ----------
    config : Any
        A pipeline config with ``output_dir``/``project``/``job_id`` fields.
    job_type : str
        Job-type folder name, e.g. ``"tomograms"``. Doubles as the artifact
        name in the untracked default, which is why the two vocabularies
        are deliberately the same.
    create : bool, optional
        Whether a missing project marker may be created (prompting at a
        terminal). Default ``False`` keeps this function pure, which is
        what lets a process that does not own the run call it to agree on a
        path without racing the owner. Only the one process that owns the run passes
        ``True`` -- see `_tracked_output_dir`.
    tracked : bool, optional
        Whether the run is tracked. Default `is_tracked`: whether ``project``
        or ``job_id`` is set. A command that tracks every run, as
        ``specter reconstruct particles`` does, passes ``True``; reading its
        unset ``project``/``job_id`` as untracked would hand ``Job`` the
        ``<job_type>/`` default and nest the run in
        ``<job_type>/<job_type>/J001``.

    Returns
    -------
    str
        The untracked output directory, or the root of the tracked job tree.
    """
    if config.output_dir is not None:
        return str(config.output_dir)
    if is_tracked(config) if tracked is None else tracked:
        # The same order `specter jobs` looks in, so that it lists the runs
        # made with the same settings.
        if jobs_dir := os.environ.get("SPECTER_JOBS_DIR"):
            return jobs_dir
        root = ensure_project_root() if create else find_specter_project_root()
        return str(root)
    return default_output_dir(job_type)


def _deterministic_tracked_path(config: Any, job_type: str) -> str:
    """
    Compute a tracked job's directory as a pure string join -- no
    filesystem access, no `specter.jobs.Job` involved.

    ``output_dir/[project/]job_type/job_id``, matching exactly what
    `specter.jobs.Job` itself would resolve to. Requires ``config.job_id``
    to already be set (see `_tracked_output_dir`'s docstring for why: this
    exists specifically for callers -- a pipeline computing where a
    *sibling* pipeline's tracked output will land -- that need to agree on the path without opening a real `Job`
    themselves).

    Parameters
    ----------
    config : Any
        A pipeline config with ``output_dir``/``project``/``job_id``
        fields, ``job_id`` set.
    job_type : str
        Job-type folder name, e.g. ``"tomograms"``.

    Returns
    -------
    str
        The directory a `Job` with this config would resolve to.
    """
    parts = [resolve_output_dir(config, job_type)]
    if config.project is not None:
        parts.append(config.project)
    parts.extend([job_type, config.job_id])
    return os.path.join(*parts)


def _reserve_next_job_id(project: str | None, base_dir: str) -> str:
    """
    Compute (but don't create) the next free job id for a project -- the
    same read-only scan `specter.jobs.Job` itself does when auto-numbering.

    For a caller that needs to pin an id *before* a chained sub-call opens
    the real `Job` (e.g. `run_tilt_series` cascading tracking into a
    `tomogram_config` it's about to pass to `run_build_tomogram`), so both
    the sub-call and this caller's own later `_deterministic_tracked_path`
    computation agree on the same directory without the sub-call needing
    to hand anything back. Same narrow scan-then-create race window as
    `Job`'s own auto-numbering -- already accepted there, not a new risk
    introduced here.

    Parameters
    ----------
    project : str, optional
        Project name, or ``None`` for the implicit default project.
    base_dir : str
        Root directory jobs are created under, i.e. a resolved
        ``output_dir`` (see `resolve_output_dir`).

    Returns
    -------
    str
        The job id the next `Job(...)` opened for this project would get.
    """
    from pathlib import Path

    from specter.jobs._job import _next_job_id

    project_dir = Path(base_dir) if project is None else Path(base_dir) / project
    return _next_job_id(project_dir)


@contextmanager
def _tracked_output_dir(
    config: Any, job_type: str, is_main: bool = True
) -> Iterator[str]:
    """
    Resolve where a run's output goes, opening a job.json record if the
    caller opted in via ``project`` or ``job_id``.

    Untracked (the default -- ``project`` and ``job_id`` both unset):
    yields ``config.output_dir`` itself, no `specter.jobs.Job` involved.

    Tracked: yields the job directory, ``output_dir/[project/]job_type/J0NN``
    -- the same ``output_dir`` the untracked case writes straight into,
    now read as the root of a numbered tree rather than as the leaf. See
    `resolve_output_dir` for the full table, including what each case
    falls back to when ``output_dir`` is unset.
    Only ``is_main`` actually opens the `Job` -- creating the directory,
    writing ``job.json``, recording status on exit. A process that does
    not own the run passes ``is_main=False`` and, given a pinned
    ``job_id``, gets the *same* path as a pure, deterministic string join,
    without touching the filesystem or racing the owner to auto-number a
    :class:`~specter.jobs.Job`. No pipeline does so at present: Lightning's
    launcher, which re-ran a reconstruction's whole CLI once per GPU, was
    the reason, and the training loop that replaced it replicates only the
    fit.

    Parameters
    ----------
    config : Any
        A pipeline config with ``output_dir``/``project``/``job_id``
        fields (``ParticleStackConfig``, ``MicrographConfig``, or
        ``TiltSeriesConfig``).
    job_type : str
        Job-type folder name, e.g. ``"particles"`` -- matches the artifact
        vocabulary `default_output_dir` already uses.
    is_main : bool
        Whether this process should open the `Job` itself. Pipelines with
        no multi-process dispatch (micrograph, tilt series) never need to
        pass this; it defaults to always opening it.

    Yields
    ------
    str
        The directory to write output into.
    """
    if not is_tracked(config):
        yield resolve_output_dir(config, job_type)
        return

    if not is_main:
        yield _deterministic_tracked_path(config, job_type)
        return

    import dataclasses

    import specter.jobs as jobs

    # This branch owns the run (is_main), so it is the one place allowed
    # to create a missing project marker -- see resolve_output_dir's
    # `create` argument for why non-main ranks must not.
    root = resolve_output_dir(config, job_type, create=True)
    # Passed rather than set via jobs.base_directory(): that writes a
    # process-global which nothing here restores, so every later bare Job()
    # in the same interpreter -- a notebook, a second pipeline, the next test
    # -- would silently inherit this run's root instead of $SPECTER_JOBS_DIR.
    # base_directory() is the notebook-facing session setter, not a channel
    # for library code to move an argument a few frames down.
    with jobs.Job(job_type, config.project, job_id=config.job_id, base_dir=root) as job:
        job.log(dataclasses.asdict(config))
        yield str(job.dir)


def _seed_or_draw(seed: int | None, *, announce: bool = True) -> int:
    """
    Seed every draw from ``seed``, or from a freshly drawn seed that is printed.

    Parameters
    ----------
    seed : int, optional
        The configured seed, or ``None`` to draw one.
    announce : bool, optional
        Whether to print a drawn seed. A process that does not own the run
        passes ``False`` so the notice appears once per run.

    Returns
    -------
    int
        The seed the run was seeded with.
    """
    if seed is None:
        seed = _draw_seed(announce=announce)
    specter.seed(seed)
    return seed


def _draw_seed(*, announce: bool = True) -> int:
    """
    A fresh seed from the global stream, printed unless `announce` is False.

    Parameters
    ----------
    announce : bool, optional
        Whether to print the drawn seed.

    Returns
    -------
    int
        A seed in ``[0, 2**31 - 1)``.
    """
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    if announce:
        console.print(f"[dim]No seed given -- using seed={seed}[/dim]")
    return seed


def _crowd_min_distance(configured: float | None, max_diameter: float) -> float | None:
    """
    Resolve a config's ``crowd_min_distance``.

    ``0`` disables the minimum distance (``None``), ``None`` defaults to the
    template's own maximum diameter, and any other value is used as given.
    """
    if configured == 0:
        return None
    if configured is None:
        return max_diameter
    return configured


def _absorption_alpha(config: Any, alpha: float) -> float:
    """
    The amplitude contrast a run images with: `alpha`, or 0 under
    ``absorption_model="inelastic_mfp"``.

    A dataset's amplitude contrast is not a measurement of absorption -- CTF
    estimation takes it as an input and never fits it -- so under the
    mean-free-path model it is dropped rather than allowed to override.
    Leaving it in would double-count against the mean-free-path term, which
    `Propagation` rejects outright. See `potential.apply_amplitude_contrast`
    for the evidence.
    """
    return 0.0 if config.absorption_model == "inelastic_mfp" else alpha


def _ice_model(config: Any) -> IceModel | None:
    """A config's ``ice_model``, with the ``"none"`` sentinel read as None."""
    return None if config.ice_model == "none" else config.ice_model


def _n_frames(config: Any, dose: torch.Tensor) -> int:
    """A config's ``n_frames``, or one frame per e/A^2 of the mean dose."""
    return config.n_frames if config.n_frames is not None else int(dose.mean().item())


def _mm_to_angstrom(value_mm: float) -> float:
    """Convert a length in millimetres (a config's ``cs``/``cc``) to Angstrom."""
    return value_mm * 1e7


def _normalize_images(images: torch.Tensor) -> torch.Tensor:
    """Standardise each (H, W) image of a stack to zero mean and unit std."""
    mean = images.mean(dim=(-2, -1), keepdim=True)
    std = images.std(dim=(-2, -1), keepdim=True)
    return (images - mean) / std.clamp(min=1e-8)


def _print_total_time(t_start: float) -> None:
    """Print a run's closing ``Total time`` footer, measured from ``t_start``."""
    elapsed = time.perf_counter() - t_start
    console.print(f"\n[bold]Total time:[/bold] {format_elapsed(elapsed)}")


class _HostStack:
    """Copy batches into one CPU stack without retaining or concatenating them."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.count = 0
        self.tensor: torch.Tensor | None = None

    def append(self, batch: torch.Tensor, at: torch.Tensor | None = None) -> None:
        """Put `batch` after the last one, or at the positions `at` of the stack."""
        end = self.count + len(batch)
        if end > self.n:
            raise RuntimeError("generation produced more images than requested")
        if self.tensor is None:
            self.tensor = torch.empty(
                (self.n, *batch.shape[1:]), dtype=batch.dtype, device="cpu"
            )
        elif (
            batch.shape[1:] != self.tensor.shape[1:] or batch.dtype != self.tensor.dtype
        ):
            raise RuntimeError(
                "generation changed image shape or dtype between batches"
            )
        if at is None:
            self.tensor[self.count : end].copy_(batch.detach())
        else:
            self.tensor[at] = batch.detach().cpu()
        self.count = end

    def finish(self) -> torch.Tensor:
        if self.tensor is None or self.count != self.n:
            raise RuntimeError(
                f"generation produced {self.count} images, expected {self.n}"
            )
        return self.tensor


def _save_exitwave_pair(
    ew: torch.Tensor,
    suffix: str,
    output_dir: str,
    filename: str,
    pad_fft: bool,
    n_pixels: int,
    pixel_size: float,
) -> None:
    """
    Save an exit-wave tensor's magnitude and phase as separate .mrcs files,
    with `pixel_size` (Angstrom) in each header.
    """
    from specter.io import write_mrc

    if pad_fft:
        ew = center_crop(ew, n_pixels, dim=(-2, -1))
    os.makedirs(output_dir, exist_ok=True)
    mag_path = os.path.join(output_dir, f"{filename}_{suffix}_magnitude.mrcs")
    phase_path = os.path.join(output_dir, f"{filename}_{suffix}_phase.mrcs")
    write_mrc(mag_path, ew.abs(), pixel_size)
    console.print(f"  [green]✓[/green] {mag_path}")
    write_mrc(phase_path, ew.angle(), pixel_size)
    console.print(f"  [green]✓[/green] {phase_path}")


# One item's outputs, on the host; None for one not collected.
_ItemResult = tuple[torch.Tensor | None, ...]


def _item_worker(
    job: Callable[[int, str], _ItemResult],
    device: str,
    pending: Any,
    done: Any,
    threads: int,
) -> None:
    """
    Run `job` on `device` for each index `pending` hands out, until None.

    Module-level so it survives pickling into a spawned process. Each result,
    or the traceback of the error that ended the worker, goes to `done`.
    """
    torch.set_num_threads(threads)
    torch.cuda.set_device(torch.device(device))
    try:
        with torch.no_grad():
            while (i := pending.get()) is not None:
                # As arrays, which pickle by value: a tensor crosses as a
                # handle to this process's memory, gone once it exits.
                outputs = tuple(
                    None if t is None else t.numpy() for t in job(i, device)
                )
                done.put((i, outputs, None))
    except BaseException:  # reported to the parent, then re-raised
        done.put((-1, None, traceback.format_exc()))
        raise


def _map_on_devices(
    jobs: Sequence[Callable[[int, str], _ItemResult]],
    devices: Sequence[str],
    n: int,
    description: str,
) -> list[_ItemResult]:
    """
    ``jobs[k](i, devices[k])`` for every index ``i < n``, in index order.

    For a run of independent items, each seeded by its own index (the tilts
    of a series, the micrographs of a run), so that an item's outputs do not
    depend on the device or the order the items are taken in. With one
    device the items run in this process. With several each device gets a
    spawned process and its own job, and each process takes the next item
    not yet started until none is left, so that slower items even out.
    Processes rather than threads: an item is many small kernels launched
    from Python, and threads sharing one interpreter took a 41-tilt series
    from 271 s on one L40 only to 149 s on two and 170 s on four.

    Parameters
    ----------
    jobs : sequence of callable
        One per device: ``(i, device) -> outputs``, a tuple of host tensors
        or None. Picklable when there are several devices, and holding no
        device tensors then.
    devices : sequence of str
        The compute devices; several must be distinct GPUs.
    n : int
        Items.
    description : str
        Label of the progress bar.

    Returns
    -------
    list of tuple
        Each item's outputs.
    """
    results: list[_ItemResult | None] = [None] * n
    if len(devices) == 1:
        with torch.no_grad():
            for i in track(range(n), description=description):
                results[i] = jobs[0](i, devices[0])
        return [r for r in results if r is not None]

    ctx = multiprocessing.get_context("spawn")
    pending = ctx.Queue()
    done = ctx.Queue()
    for i in range(n):
        pending.put(i)
    for _ in devices:
        pending.put(None)
    threads = max(1, (os.cpu_count() or 1) // len(devices))
    workers = [
        ctx.Process(
            target=_item_worker,
            args=(job, device, pending, done, threads),
            daemon=True,
        )
        for job, device in zip(jobs, devices, strict=True)
    ]
    for worker in workers:
        worker.start()
    try:
        for _ in track(range(n), description=description):
            # Polled, so that a worker that dies without reporting is noticed.
            while True:
                try:
                    i, outputs, error = done.get(timeout=5.0)
                    break
                except queue.Empty:
                    dead = [
                        (d, w.exitcode)
                        for d, w in zip(devices, workers, strict=True)
                        if w.exitcode not in (None, 0)
                    ]
                    if dead:
                        detail = ", ".join(f"{d} (exit {c})" for d, c in dead)
                        raise RuntimeError(f"worker(s) failed: {detail}") from None
            if error is not None:
                raise RuntimeError(f"a worker failed:\n{error}")
            results[i] = tuple(
                None if a is None else torch.from_numpy(a) for a in outputs
            )
        for worker in workers:
            worker.join()
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
    return [r for r in results if r is not None]


def _distinct_gpus(devices: Sequence[str], command: str, device: str) -> None:
    """Refuse a device list that is not distinct GPUs."""
    if len(devices) > 1 and any(not d.startswith("cuda") for d in devices):
        raise ValueError(
            f"{command}: device={device!r} lists several devices; a list may "
            "name GPUs only (e.g. '0,1,2,3')."
        )
    if len(set(devices)) != len(devices):
        raise ValueError(f"{command}: device={device!r} names a GPU twice.")
