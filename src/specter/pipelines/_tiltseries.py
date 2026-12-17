"""Tilt-series generation pipeline: `TiltSeriesConfig` in, .mrcs + .star out.

This is the imaging half of the cryo-ET pipeline only -- it loads a
pre-built specimen volume from ``config.volume_path`` and simulates the
tilted acquisition. For the specimen-building half, see `specter build
tomogram` (`specter.pipelines.run_build_tomogram`/`TomogramConfig`), which
writes a `.mrc` volume this pipeline then loads directly.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import multiprocessing
import queue
import time
import traceback
from collections.abc import Callable
from typing import Any, cast
from pathlib import Path

import torch

import specter
from specter.config import (
    TiltSeriesConfig,
    TomogramConfig,
    validate_config,
)
from specter.config import parse_scalar_or_range
from specter.ice import resolve_icemaker
from specter.imaging import CTF, Exposure, Poses, RigidBodies, Sample, TiltSeries
from specter.imaging._stages import SEED_STAGE_SPECIMEN, read_dose_weights
from specter.random_seed import derive_seed
from specter.io import create_micrograph_starfile, write_mrc
from specter.specimen import load_specimen_volume, volume_field_of_view

from specter.devices import parse_device, resolve_available_device
from specter.settings import (
    Deformation,
    Ice,
    Propagation,
    TiltGeometry,
    bundle_from_config,
)
from specter.progress import console, section, track
from ._common import (
    _Microscope,
    _absorption_alpha,
    _mm_to_angstrom,
    _normalize_images,
    _print_total_time,
    _seed_or_draw,
    _reserve_next_job_id,
    _save_exitwave_pair,
    _tracked_output_dir,
    resolve_output_dir,
)
from ._tomogram import run_build_tomogram, tomogram_output_path


def run_tilt_series(
    config: TiltSeriesConfig, *, tomogram_config: TomogramConfig | None = None
) -> None:
    """
    Load a specimen volume, simulate a cryo-ET tilt series, and save it as
    ``.mrcs`` + ``.star``.

    Parameters
    ----------
    config : TiltSeriesConfig
        Fully-resolved run configuration, e.g. from
        :func:`specter.config.load_config`, or constructed directly in
        Python. ``config.volume_path`` must be set -- e.g. the output of
        `specter build tomogram` -- unless ``tomogram_config`` is given.
    tomogram_config : TomogramConfig, optional
        If given, build this specimen volume first (`run_build_tomogram`)
        and use its output as this run's specimen -- chaining `specter
        build tomogram` + `specter simulate tiltseries` in one call.
        ``config.volume_path`` must be unset in this case (the two
        specimen sources are mutually exclusive). Always builds exactly
        one tomogram (`run_build_tomogram`'s ``n_tomograms=1`` default,
        not exposed here) -- for several tomograms, call
        `run_build_tomogram(tomogram_config, n_tomograms=N)` yourself and
        loop `run_tilt_series(config=..., ...)` over each resulting
        ``volume_path`` instead. Unless ``tomogram_config.seed`` is set, the
        tomogram is seeded from ``config.seed`` (drawn and printed first if
        unset), so the one seed reproduces specimen and series together.

        If this run is tracked (``config.project``/``job_id`` set) and
        ``tomogram_config`` wasn't independently configured for tracking,
        ``tomogram_config``'s project and output_dir are set to match --
        one tracked chained call then produces two separate jobs, one
        "tomograms" and one "tiltseries", under the same project, linked
        implicitly by this run's ``volume_path`` pointing into the
        tomogram job's directory. Give ``tomogram_config`` its own
        ``project``/``job_id`` explicitly to opt out of this (e.g. to
        reuse one tracked tomogram build across several tiltseries runs in
        a different project).
    """
    # Checked before a chained tomogram build, which can take many minutes,
    # rather than after it; none of it reads the volume.
    validate_config(config)
    deformation = bundle_from_config(
        Deformation,
        config,
        prefix="deformation_",
        hole_offset=parse_scalar_or_range(config.deformation_hole_offset),
    )
    if config.deformation_picks_dir is not None and deformation.model is None:
        raise ValueError(
            "deformation_picks_dir is set but deformation_model is 'none': "
            "there is no bend to move the picks by"
        )
    if config.deformation_labels is not None:
        if deformation.model is None:
            raise ValueError(
                "deformation_labels is set but deformation_model is 'none': "
                "there is no bend to move the labelled objects by"
            )
        if not os.path.isfile(config.deformation_labels):
            raise FileNotFoundError(
                f"deformation_labels={config.deformation_labels!r} does not exist"
            )

    if tomogram_config is not None:
        if config.volume_path:
            raise ValueError(
                "run_tilt_series: tomogram_config and config.volume_path "
                "can't both be set -- pass exactly one specimen source: "
                "tomogram_config to build a fresh volume first, or "
                "config.volume_path to reuse an already-built one."
            )

        # Cascade project (+ output_dir) from the outer run, but only if
        # tomogram_config wasn't independently configured for tracking at
        # all -- an explicit tomogram_config.project must never be
        # silently overridden.
        if (
            tomogram_config.project is None
            and tomogram_config.job_id is None
            and (config.project is not None or config.job_id is not None)
        ):
            tomogram_config = dataclasses.replace(
                tomogram_config,
                project=config.project,
                output_dir=tomogram_config.output_dir or config.output_dir,
            )

        # Whichever way tracking ended up on for tomogram_config -- cascaded
        # above, or the caller's own explicit project -- an unpinned job_id
        # can't be known ahead of time by tomogram_output_path below, which
        # runs *after* run_build_tomogram returns using this same config
        # object. Reserve one now so both agree on the same path without
        # either function handing anything back to the other (see
        # _tracked_output_dir's is_main).
        if (
            tomogram_config.project is not None or tomogram_config.job_id is not None
        ) and tomogram_config.job_id is None:
            root = resolve_output_dir(tomogram_config, "tomograms", create=True)
            job_id = _reserve_next_job_id(tomogram_config.project, root)
            tomogram_config = dataclasses.replace(
                tomogram_config, job_id=job_id, output_dir=root
            )

        # One seed reproduces the whole chained run: the series' own seed,
        # drawn now and printed if unset, also seeds the tomogram, unless that
        # config names its own. Derived rather than shared, so the specimen's
        # draws and the series' are separate streams.
        seed = config.seed if config.seed is not None else _seed_or_draw(None)
        config = dataclasses.replace(config, seed=seed)
        if tomogram_config.seed is None:
            tomogram_config = dataclasses.replace(
                tomogram_config, seed=derive_seed(seed, SEED_STAGE_SPECIMEN)
            )

        # The series knows which axis it tilts about; a tomogram widened for
        # a tilt range is widened for this one.
        if (
            tomogram_config.max_tilt_angle is not None
            and tomogram_config.tilt_axis != config.tilt_axis
        ):
            tomogram_config = dataclasses.replace(
                tomogram_config, tilt_axis=config.tilt_axis
            )

        section("Building specimen volume (tomogram_config)")
        run_build_tomogram(tomogram_config)
        config = dataclasses.replace(
            config, volume_path=tomogram_output_path(tomogram_config)
        )

    if not config.volume_path:
        raise ValueError(
            "run_tilt_series: config.volume_path must be set to a "
            "pre-built specimen volume -- build one first with `specter "
            "build tomogram`, or pass tomogram_config to build one as "
            "part of this call."
        )

    specter.set_verbosity(logging.INFO)
    devices = parse_device(resolve_available_device(config.device))
    if devices.is_multi and any(not d.startswith("cuda") for d in devices.devices):
        raise ValueError(
            f"run_tilt_series: device={config.device!r} lists several devices; "
            "a list may name GPUs only (e.g. '0,1,2,3')."
        )
    if len(set(devices.devices)) != len(devices.devices):
        raise ValueError(
            f"run_tilt_series: device={config.device!r} names a GPU twice."
        )
    device_target = devices.primary

    t_start = time.perf_counter()

    run_seed = _seed_or_draw(config.seed)

    # --- Loading specimen volume ---
    section(f"Loading specimen volume from {config.volume_path}")
    volume = load_specimen_volume(config.volume_path)
    console.print(f"  Volume shape: {tuple(volume.shape)}  (Z, Y, X)")

    # --- Preparing the series ---
    section("Preparing the tilt series")
    dx = config.voxel_size
    # A tomogram built with max_tilt_angle is wider than what it is meant
    # to be imaged at, and says so in its header.
    field_of_view = volume_field_of_view(config.volume_path)
    if config.micrograph_size is not None:
        micrograph_size = config.micrograph_size
    elif field_of_view is not None:
        micrograph_size = field_of_view[-1]
        console.print(
            f"  Image size: {micrograph_size} px, the field of view the "
            "volume was built around"
        )
    else:
        micrograph_size = int(volume.shape[-1])
    angles = torch.linspace(
        config.min_tilt_angle, config.max_tilt_angle, config.n_tilts
    )
    console.print(
        f"  Tilt angles: {config.n_tilts} steps from {config.min_tilt_angle}° "
        f"to {config.max_tilt_angle}°"
    )

    cs_angstrom = _mm_to_angstrom(config.cs)
    # The mean-free-path model replaces the amplitude-contrast ratio as the
    # source of the imaginary potential; keeping both would absorb twice.
    alpha = _absorption_alpha(config, config.alpha)

    ctf_params = {
        "cs": torch.tensor([cs_angstrom]),
        "dfu": torch.tensor([config.defocus]),
    }
    if config.phase_shift_rad:
        ctf_params["phaseshift"] = torch.tensor([config.phase_shift_rad])

    ice = bundle_from_config(
        Ice, config, prefix="ice_", parameterization=config.bulk_scattering_factors
    )
    # The ice library on the compute device, as the micrograph pipeline
    # builds it: with the volume on the host, `blend_ice_into_volume` then
    # tiles, splats, convolves and blends the ice on the device a z-slab at
    # a time. Resolved on the host it ran all of that on the CPU over the
    # whole canvas: 521 of the 784 s of a 61-tilt series at 5 A (300 x 1200 x
    # 1200), at 84 GiB of host memory.
    icemaker = resolve_icemaker(
        ice.model,
        dx,
        nxy=(int(volume.shape[-2]), int(volume.shape[-1])),
        nz=int(volume.shape[-3]),
        ice_cache_dir=ice.cache_dir,
        parameterization=ice.parameterization,
    )
    if icemaker is not None and torch.device(device_target).type != "cpu":
        icemaker = icemaker.to(device_target)
    microscope = _Microscope.from_config(config)
    weights, weights_max_frequency = read_dose_weights(microscope.camera)
    exposure = Exposure.tilt_series(
        config.dose_per_tilt,
        config.n_tilts,
        n_frames=microscope.camera.n_frames,
        weights=weights,
        weights_max_frequency=weights_max_frequency,
    )
    tilt = bundle_from_config(TiltGeometry, config)
    rigid_bodies = None
    if deformation.model is not None:
        rigid_bodies = _load_rigid_bodies(config, tuple(volume.shape[-3:]))
    series = Sample.from_volume(volume, dx).tilt_series(
        Poses.tilt_series(angles, axis=tilt.tilt_axis),
        exposure,
        voltage=config.voltage,
        micrograph_size=micrograph_size,
        ice=ice,
        icemaker=icemaker,
        damaged=microscope.damages_specimen,
        tilt=tilt,
        deformation=deformation,
        rigid_bodies=rigid_bodies,
        interpolation=config.interpolation,
        seed=run_seed,
        objective_aperture=config.objective_aperture,
        propagation=bundle_from_config(Propagation, config, alpha=alpha),
    )
    ctf = CTF(ctf_params)

    with _tracked_output_dir(config, "tiltseries") as output_dir:
        # --- Generating ---
        where = ", ".join(devices.devices)
        section(f"Generating tilt series on {where}")

        image_tilt = _TiltImager(
            microscope,
            ctf,
            exposure,
            config.coincidence_radius,
            run_seed,
            config.save_exitwaves,
        )
        images_list: list[torch.Tensor] = []
        exitwaves_list: list[torch.Tensor] = []
        for image, exitwave in _image_tilts(
            series, list(devices.devices), config.n_tilts, image_tilt
        ):
            images_list.append(image)
            if exitwave is not None:
                exitwaves_list.append(exitwave)
        images = torch.cat(images_list)  # (n_tilts, H, W)
        exitwaves = torch.cat(exitwaves_list) if config.save_exitwaves else None

        # --- Post-processing ---
        if config.normalize_tilt_series:
            section("Normalizing")
            images = _normalize_images(images)

        # --- Saving ---
        section("Saving")

        os.makedirs(output_dir, exist_ok=True)

        mrcs_path = os.path.join(output_dir, config.filename + ".mrcs")
        write_mrc(mrcs_path, images, dx)
        console.print(f"  [green]✓[/green] {mrcs_path}")

        ctf_params_broadcast = {
            "cs": torch.full((config.n_tilts,), cs_angstrom),
            "dfu": torch.full((config.n_tilts,), config.defocus),
        }
        if "phaseshift" in ctf_params:
            ctf_params_broadcast["phaseshift"] = ctf_params["phaseshift"].expand(
                config.n_tilts
            )
        create_micrograph_starfile(
            n=config.n_tilts,
            voltage=config.voltage,
            pixel_size=dx,
            alpha=alpha,
            ctf_params=ctf_params_broadcast,
            output_dir=output_dir,
            filename=config.filename,
            dose_per_angstrom=config.dose_per_tilt,
            coincidence_radius=config.coincidence_radius,
            tilt_angles=angles,
        )

        if series.deflection is not None:
            _save_deformation_truth(
                series,
                tuple(volume.shape[-3:]),
                angles,
                run_seed,
                output_dir,
                config,
            )

        if exitwaves is not None:
            ew_prefix = "exitwave" if ice.model is not None else "clean_exitwave"
            section(f"Saving {ew_prefix.replace('_', ' ')}")
            _save_exitwave_pair(
                exitwaves,
                ew_prefix,
                output_dir,
                config.filename,
                config.pad_fft,
                micrograph_size,
                dx,
            )

    _print_total_time(t_start)


def _load_rigid_bodies(
    config: TiltSeriesConfig, shape: tuple[int, ...]
) -> RigidBodies | None:
    """
    The specimen's rigid bodies: from ``deformation_labels``, or from the
    ``_protein_labels.mrc`` `specter build tomogram` wrote beside the volume.
    None when there is neither, and the whole specimen follows the film.
    """
    import mrcfile

    path = config.deformation_labels
    if path is None:
        beside = os.path.splitext(config.volume_path)[0] + "_protein_labels.mrc"
        if not os.path.isfile(beside):
            console.print(
                "  No label volume beside the specimen: every voxel follows "
                "the bend, particles included (deformation_labels)"
            )
            return None
        path = beside
    with mrcfile.mmap(path, permissive=True) as mrc:
        if mrc.data.shape != shape:
            raise ValueError(
                f"label volume {path!r} is {mrc.data.shape}, but the specimen "
                f"volume is {shape}"
            )
        bodies = RigidBodies.from_labels(mrc.data, config.voxel_size)
    console.print(f"  Rigid bodies: {len(bodies):,} labelled objects from {path}")
    return bodies


def _save_deformation_truth(
    series: TiltSeries,
    shape: tuple[int, ...],
    angles: torch.Tensor,
    seed: int,
    output_dir: str,
    config: TiltSeriesConfig,
) -> None:
    """
    Write the bend each tilt imaged: the full deflection as an ``.mrc``, a
    ``.json`` of how much of it each tilt saw, and, with
    ``deformation_picks_dir``, the specimen's picks moved per tilt.

    Positions are in Angstrom from voxel ``(nz // 2, ny // 2, nx // 2)`` of
    the specimen volume, the rotation centre, whose z slice is the bend's
    midplane; a pick file's corner-relative location ``i * voxel_size`` is
    shifted by that voxel's.
    """

    nz, ny, nx = shape
    dx = config.voxel_size
    deflection = series.deflection
    assert deflection is not None

    y = (torch.arange(ny, dtype=torch.float64) - ny // 2) * dx
    x = (torch.arange(nx, dtype=torch.float64) - nx // 2) * dx
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    w = deflection(gx, gy)[0]
    map_path = os.path.join(output_dir, config.filename + "_deflection.mrc")
    write_mrc(map_path, w[None], dx, stack=True)
    console.print(f"  [green]✓[/green] {map_path}")

    d = series.deformation
    record = {
        "model": d.model,
        "height": d.height,
        "hole_radius": d.hole_radius if d.model == "dome" else None,
        "hole_offset": list(d.hole_offset) if d.model == "dome" else None,
        "correlation_length": (d.correlation_length if d.model == "random" else None),
        "burst_dose": d.burst_dose,
        "seed": seed,
        "voxel_size": dx,
        "origin_voxel_zyx": [nz // 2, ny // 2, nx // 2],
        "half_depth": nz * dx / 2.0,
        "rigid_bodies": 0 if series.rigid_bodies is None else len(series.rigid_bodies),
        "deflection_map": os.path.basename(map_path),
        "kinematics": (
            "A specimen point (x, y, z), in Angstrom from origin_voxel_zyx with "
            "z from the midplane, is imaged by tilt i at (x - f_i z' dw/dx, "
            "y - f_i z' dw/dy, z + f_i w), w(x, y) the deflection map and z' = "
            "z clamped to +-half_depth; its material is turned about x by "
            "f_i dw/dy and about y by -f_i dw/dx. A point of a rigid body is "
            "carried by that motion evaluated at the body's centre."
        ),
        "tilts": [
            {
                "index": i,
                "angle": float(angles[i]),
                "dose": float(series.pre_exposure[i]) + float(series.doses[i]) / 2,
                "fraction": series.bend_fraction(i),
            }
            for i in range(len(series))
        ],
    }
    json_path = os.path.join(output_dir, config.filename + "_deformation.json")
    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)
    console.print(f"  [green]✓[/green] {json_path}")

    if config.deformation_picks_dir is None:
        return
    sources = sorted(Path(config.deformation_picks_dir).glob("*.ndjson"))
    if not sources:
        raise FileNotFoundError(
            f"deformation_picks_dir={config.deformation_picks_dir!r} holds no "
            ".ndjson pick files"
        )
    origin = torch.tensor([nx // 2, ny // 2, nz // 2], dtype=torch.float64) * dx
    root = Path(output_dir) / (config.filename + "_picks")
    for source in sources:
        rows = [json.loads(line) for line in source.read_text().splitlines() if line]
        for i in range(len(series)):
            out = root / f"tilt_{i:03d}" / source.name
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                for row in _deform_picks(series, rows, i, origin):
                    f.write(json.dumps(row) + "\n")
    console.print(
        f"  [green]✓[/green] {root}/ ({len(sources)} pick files x {len(series)} tilts)"
    )


def _deform_picks(
    series: TiltSeries, rows: list[dict], i: int, origin: torch.Tensor
) -> list[dict]:
    """
    Copick rows as tilt `i` imaged them.

    Every location and path point of the file is moved in one call to
    `TiltSeries.displaced`, and every orientation turned in one call to
    `TiltSeries.rotation`, evaluated at the row's location.

    Parameters
    ----------
    series : TiltSeries
        The bent series.
    rows : list of dict
        Copick pick rows, with ``location`` and optionally ``path`` and
        ``xyz_rotation_matrix``, in Angstrom from the volume's corner.
    i : int
        The tilt.
    origin : torch.Tensor
        ``(3,)`` position of the rotation centre in the rows' frame.

    Returns
    -------
    list of dict
        Copies of `rows` with moved locations and paths and turned
        orientations.
    """
    if not rows:
        return []

    def xyz(p: dict) -> list[float]:
        return [p["x"], p["y"], p["z"]]

    at = torch.tensor([xyz(r["location"]) for r in rows], dtype=torch.float64)
    at = at - origin
    path_points = [xyz(p) for r in rows for p in r.get("path", [])]
    points = at
    if path_points:
        path = torch.tensor(path_points, dtype=torch.float64) - origin
        points = torch.cat([at, path])
    moved = (series.displaced(points, i) + origin).tolist()
    has_rotation = ["xyz_rotation_matrix" in r for r in rows]
    turns = series.rotation(at, i) if any(has_rotation) else None

    out = []
    k = len(rows)
    for n, row in enumerate(rows):
        row = dict(row)
        x, y, z = moved[n]
        row["location"] = {"x": x, "y": y, "z": z}
        if "path" in row:
            new_path = []
            for _ in row["path"]:
                px, py, pz = moved[k]
                new_path.append({"x": px, "y": py, "z": pz})
                k += 1
            row["path"] = new_path
        if has_rotation[n]:
            rotation = torch.tensor(row["xyz_rotation_matrix"], dtype=torch.float64)
            row["xyz_rotation_matrix"] = (turns[n] @ rotation).tolist()
        out.append(row)
    return out


@dataclasses.dataclass
class _TiltImager:
    """
    One tilt's detected image, and its exit wave when kept, on the host.

    An object rather than a closure, so that it pickles into the processes
    of a multi-device run with the series.
    """

    microscope: _Microscope
    ctf: CTF
    exposure: Exposure
    coincidence_radius: torch.Tensor | float
    seed: int | None
    save_exitwaves: bool

    def __call__(
        self, series: TiltSeries, i: int, device: str
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        waves = series.scatter(i, device=device)
        exitwave = waves.pixels().cpu() if self.save_exitwaves else None
        image = self.microscope.image(
            waves,
            self.ctf,
            self.exposure[i : i + 1],
            coincidence_radius=self.coincidence_radius,
            seed=self.seed,
        )
        return image.array.cpu(), exitwave


_TiltResult = tuple[torch.Tensor, torch.Tensor | None]


def _tilt_worker(
    series: TiltSeries,
    device: str,
    image_tilt: Callable[[TiltSeries, int, str], _TiltResult],
    pending: Any,
    done: Any,
    threads: int,
) -> None:
    """
    Image the tilts `pending` hands out on `device` until it hands out None.

    Module-level so it survives pickling into a spawned process. Each result,
    or the traceback of the error that ended the worker, goes to `done`.
    """
    torch.set_num_threads(threads)
    torch.cuda.set_device(torch.device(device))
    try:
        with torch.no_grad():
            while (i := pending.get()) is not None:
                image, exitwave = image_tilt(series, i, device)
                # As arrays, which pickle by value: a tensor crosses as a
                # handle to this process's memory, gone once it exits.
                done.put(
                    (
                        i,
                        image.numpy(),
                        None if exitwave is None else exitwave.numpy(),
                        None,
                    )
                )
    except BaseException:  # reported to the parent, then re-raised
        done.put((-1, None, None, traceback.format_exc()))
        raise


def _image_tilts(
    series: TiltSeries,
    devices: list[str],
    n_tilts: int,
    image_tilt: Callable[[TiltSeries, int, str], _TiltResult],
) -> list[_TiltResult]:
    """
    Every tilt's ``image_tilt(series, i, device)``, in tilt order.

    With several devices each gets a spawned process and a replica of the
    series (`TiltSeries._replica`), and each process takes the next tilt not
    yet started until none is left, so that the slower high tilts even out.
    Processes rather than threads: a tilt is many small kernels launched from
    Python, and threads sharing one interpreter took a 41-tilt series from
    271 s on one L40 only to 149 s on two and 170 s on four. The tilts are
    independent: each is rendered for its own exposure and its noise is
    drawn from the run's seed and its index, so a tilt's image does not
    depend on the device or the order the tilts are taken in.

    Parameters
    ----------
    series : TiltSeries
        The prepared series.
    devices : list of str
        The compute devices.
    n_tilts : int
        Tilts to image.
    image_tilt : callable
        ``(series, i, device) -> (image, exit wave or None)``, on the host;
        picklable when there are several devices.

    Returns
    -------
    list of tuple
        One ``(image, exit wave or None)`` per tilt.
    """
    results: list[_TiltResult | None] = [None] * n_tilts
    if len(devices) == 1:
        with torch.no_grad():
            for i in track(range(n_tilts), description="Generating tilt series"):
                results[i] = image_tilt(series, i, devices[0])
        return cast(list[_TiltResult], results)

    # On the host, so that the replicas pickle as shared memory rather than
    # as device memory; each process places its own on its device.
    series.place("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ctx = multiprocessing.get_context("spawn")
    pending = ctx.Queue()
    done = ctx.Queue()
    for i in range(n_tilts):
        pending.put(i)
    for _ in devices:
        pending.put(None)
    threads = max(1, (os.cpu_count() or 1) // len(devices))
    workers = [
        ctx.Process(
            target=_tilt_worker,
            args=(series._replica(), device, image_tilt, pending, done, threads),
            daemon=True,
        )
        for device in devices
    ]
    for worker in workers:
        worker.start()
    try:
        for _ in track(range(n_tilts), description="Generating tilt series"):
            # Polled, so that a worker that dies without reporting is noticed.
            while True:
                try:
                    i, image, exitwave, error = done.get(timeout=5.0)
                    break
                except queue.Empty:
                    dead = [
                        (d, w.exitcode)
                        for d, w in zip(devices, workers, strict=True)
                        if w.exitcode not in (None, 0)
                    ]
                    if dead:
                        detail = ", ".join(f"{d} (exit {c})" for d, c in dead)
                        raise RuntimeError(
                            f"run_tilt_series: worker(s) failed: {detail}"
                        ) from None
            if error is not None:
                raise RuntimeError(f"run_tilt_series: a worker failed:\n{error}")
            results[i] = (
                torch.from_numpy(image),
                None if exitwave is None else torch.from_numpy(exitwave),
            )
        for worker in workers:
            worker.join()
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
    return cast(list[_TiltResult], results)
