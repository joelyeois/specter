"""Particle-stack generation pipeline: `ParticleStackConfig` in, .mrcs + .star out.

An importable function behind `specter simulate particles`, callable from
`specter.cli`, from plain Python, or from a notebook, with identical behavior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import json
import logging
import multiprocessing
import os
import time

import numpy as np
import torch

import specter
from specter import rotations
from specter.arrays import compute_nz, padded_nxy
from specter.config import (
    ParticleStackConfig,
    particle_structures,
    validate_config,
)
from specter.ice import IceBank, RandomIcemaker, resolve_icemaker
from specter.image import normalize_particles
from specter.imaging import CTF, Exposure, Poses, Specimen, Structure
from specter.imaging._data import sample_uniform
from specter.imaging._stages import SEED_STAGE_STRUCTURE, read_dose_weights
from specter.io import (
    create_particle_starfile,
    extract_parameters_from_csfile,
    extract_parameters_from_starfile,
    particle_ctf_groups,
    read_orientations,
    write_mrc,
)
from specter.memory import (
    available_memory_bytes,
    estimate_peak_bytes,
    recommend_batchsize,
)
from specter.pdb import PDB
from specter.potential import molecular_mass_from_atoms
from specter.devices import parse_device, resolve_available_device
from specter.random_seed import derive_seed
from specter.settings import (
    Camera,
    Crowding,
    Ice,
    Propagation,
    bundle_from_config,
)
from specter.progress import console, section, track

from ._common import (
    _Microscope,
    _absorption_alpha,
    _ice_model,
    _n_frames,
    _crowd_min_distance,
    _mm_to_angstrom,
    _print_total_time,
    _seed_or_draw,
    _HostStack,
    _save_exitwave_pair,
    _tracked_output_dir,
)


#: (structure, potential) pairs already built in this process, keyed on every
#: config field that changes them. `specter match particles` calls
#: `run_particle_stack` ten times per run on the same structure at the same
#: pixel size, and the parse-plus-build was 40-50 s of a five-minute run; a
#: normal CLI invocation builds once per process, so it never hits this.
_POTENTIAL_CACHE: dict[tuple, tuple[PDB, torch.Tensor]] = {}
_POTENTIAL_CACHE_MAX = 4


def _potential_cache_key(
    config: ParticleStackConfig,
    pixel_size: float,
    source: str,
    centre: tuple[float, float, float] | None,
) -> tuple:
    if os.path.exists(source):
        source = os.path.realpath(source)
    species = tuple(config.atom_species) if config.atom_species is not None else None
    return (
        source,
        centre,
        config.assembly,
        config.pdb_cache_dir,
        str(config.readd_hydrogens),
        config.monomer_library_path,
        config.n_pixels,
        round(float(pixel_size), 6),
        config.scattering_factors,
        config.conv_backend,
        species,
        config.shtyrov_params_path,
        config.rcut,
        config.use_deposited_bfactors,
        config.periodic,
        config.potential_method,
        _potential_device(config),
    )


def _potential_device(config: ParticleStackConfig) -> str:
    """The device the template potential is rendered on: the run's primary."""
    return parse_device(resolve_available_device(config.device)).primary


def _structure_and_potential(
    config: ParticleStackConfig,
    pixel_size: float,
    build: bool,
    source: str | None = None,
    centre: tuple[float, float, float] | None = None,
) -> tuple[PDB, torch.Tensor]:
    """
    Parse a structure and build its potential, reusing a same-process result.

    `source` is the config's own when None; `centre`, in the file's
    coordinates, is the point put at the middle of the box, by default the
    structure's own centre.
    """
    if source is None:
        (source,), _ = particle_structures(config)
    key = _potential_cache_key(config, pixel_size, source, centre)
    if build and key in _POTENTIAL_CACHE:
        pdb, V = _POTENTIAL_CACHE[key]
        return pdb, V.clone()  # callers pad and move it; keep the cached copy pristine
    # Shtyrov fits scattering factors per bonded species, so derive the
    # bond topology from the structure unless the config supplies its own
    # atom_species list. Other parameterizations are per-element and would
    # only pay the extra gemmi pass for nothing.
    _derive_atom_species = (
        config.scattering_factors == "shtyrov" and config.atom_species is None
    )
    pdb = PDB(
        source,
        origin=centre,
        assembly=config.assembly,
        pdb_cache_dir=config.pdb_cache_dir,
        compute_atom_species=_derive_atom_species,
        readd_hydrogens=config.readd_hydrogens,
        monomer_library_path=config.monomer_library_path,
    )
    if not build:
        return pdb, torch.zeros(config.n_pixels, config.n_pixels, config.n_pixels)
    # Rendered on the compute device and moved to the host, as run_micrograph
    # does: the analytic renderer is a loop of small ops per atom, 3.3 s on
    # the CPU against 0.2 s on the device for 6bdf at 256 px. The device
    # build is not bit-reproducible run to run (~5e-7 of the potential's
    # max), so neither is a seeded stack once Poisson counts round.
    V = (
        Structure(pdb, config.scattering_factors)
        .render(
            pixel_size,
            config.n_pixels,
            method=config.potential_method,
            conv_backend=config.conv_backend,
            atom_species=config.atom_species,
            shtyrov_params_path=config.shtyrov_params_path,
            rcut=config.rcut,
            use_deposited_bfactors=config.use_deposited_bfactors,
            periodic=config.periodic,
            device=_potential_device(config),
        )
        .potential.cpu()
    )
    if len(_POTENTIAL_CACHE) >= _POTENTIAL_CACHE_MAX:
        _POTENTIAL_CACHE.pop(next(iter(_POTENTIAL_CACHE)))
    _POTENTIAL_CACHE[key] = (pdb, V)
    return pdb, V


def _file_centre(
    config: ParticleStackConfig, source: str
) -> tuple[float, float, float]:
    """The geometric centre of a structure, in its file's own coordinates."""
    pdb = PDB(
        source,
        origin=(0.0, 0.0, 0.0),
        assembly=config.assembly,
        pdb_cache_dir=config.pdb_cache_dir,
        compute_atom_species=config.scattering_factors == "shtyrov",
        readd_hydrogens=config.readd_hydrogens,
        monomer_library_path=config.monomer_library_path,
    )
    x, y, z = pdb.coordinates.mean(dim=0).tolist()
    return x, y, z


def _mixture(
    config: ParticleStackConfig, pixel_size: float
) -> tuple[list[PDB], list[torch.Tensor], list[str], list[float]]:
    """
    Every structure of the stack with its potential, and the shares of each.

    Structures in a shared frame are placed by the first one's centre. A
    centre of their own would shift each against the others, which no real
    difference between them does, and a classification would find the shift.
    """
    sources, fractions = particle_structures(config)
    if len(sources) == 1:
        pdb, V = _structure_and_potential(config, pixel_size, build=True)
        return [pdb], [V], sources, fractions
    if config.atom_species is not None:
        raise ValueError("atom_species types one structure; give one pdb_source.")
    centre = _file_centre(config, sources[0]) if config.pdb_frame == "shared" else None
    pdbs: list[PDB] = []
    potentials: list[torch.Tensor] = []
    half_box = config.n_pixels * pixel_size / 2
    for source, fraction in zip(sources, fractions, strict=True):
        pdb, V = _structure_and_potential(
            config, pixel_size, build=True, source=source, centre=centre
        )
        reach = float(pdb.coordinates.abs().max())
        if reach > half_box:
            raise ValueError(
                f"{source} reaches {reach:.0f} Å from the middle of a box whose edge "
                f"is at {half_box:.0f} Å. "
                + (
                    f"Its coordinates are taken as superposed on {sources[0]}'s; if "
                    "they are not, set pdb_frame to 'separate'. Otherwise raise "
                    "n_pixels."
                    if centre is not None
                    else "Raise n_pixels."
                )
            )
        offset = float(pdb.coordinates.mean(dim=0).norm())
        console.print(
            f"  {len(pdbs) + 1}: {source}  |  {fraction:.1%} of the particles"
            + (f"  |  centre {offset:.1f} Å from the first's" if centre else "")
        )
        pdbs.append(pdb)
        potentials.append(V)
    return pdbs, potentials, sources, fractions


def _assign_structures(n: int, fractions: list[float], seed: int) -> torch.Tensor:
    """
    Which structure each of `n` particles is, shape (n,), counted from 0.

    The numbers of each are the shares to the nearest particle, and their
    order is random. Drawn from a generator of its own, so the poses, CTF and
    noise of a stack do not depend on what it is a mixture of.
    """
    exact = torch.tensor(fractions, dtype=torch.float64) * n
    counts = exact.floor().long()
    short = n - int(counts.sum())
    counts[torch.argsort(exact - counts, descending=True, stable=True)[:short]] += 1
    generator = torch.Generator().manual_seed(
        derive_seed(seed, 0, SEED_STAGE_STRUCTURE)
    )
    ordered = torch.repeat_interleave(torch.arange(len(fractions)), counts)
    return ordered[torch.randperm(n, generator=generator)]


def run_particle_stack(config: ParticleStackConfig) -> None:
    """
    Build a scattering potential, sample poses/CTF/dose, simulate a cryo-EM
    particle stack, and save it as ``.mrcs`` + ``.star``.

    Parameters
    ----------
    config : ParticleStackConfig
        Fully-resolved run configuration, e.g. from
        :func:`specter.config.load_config`, or constructed directly in
        Python. Poses, defocus, dose, and coincidence radius are all
        randomly sampled per particle from the ranges given in ``config``,
        unless ``config.cs_path``/``config.star_path`` points
        at a real dataset to take poses and CTF from instead.

    Notes
    -----
    With several devices the particle indices are split into one contiguous
    share per device, each made by its own worker process. Every particle's
    random draws derive from ``(seed, index)``, so the stack is the one a
    single device makes.
    """
    if config.cs_path is not None and config.star_path is not None:
        raise ValueError(
            "run_particle_stack: cs_path and star_path can't both be set -- "
            "pass exactly one dataset to take poses/CTF from, or neither to "
            "sample them synthetically."
        )
    grouped = config.particles_per_micrograph is not None
    if config.micrographs_per_optics_group is not None and not grouped:
        raise ValueError("micrographs_per_optics_group needs particles_per_micrograph.")
    if grouped and (config.cs_path is not None or config.star_path is not None):
        raise ValueError(
            "particles_per_micrograph can't be set with cs_path or star_path, whose "
            "file says which particles share a micrograph."
        )
    if config.orientation_distribution_path is not None and (
        config.cs_path is not None or config.star_path is not None
    ):
        raise ValueError(
            "run_particle_stack: orientation_distribution_path can't be set "
            "with cs_path or star_path. Those copy every particle's pose from "
            "the dataset; orientation_distribution_path samples new poses "
            "from a dataset's viewing directions."
        )

    validate_config(config)

    specter.set_verbosity(logging.INFO)

    devices = parse_device(resolve_available_device(config.device)).devices
    t_start = time.perf_counter()

    # Seeds the up-front draws (poses, defocus, dose) on the global stream;
    # the draws inside each forward pass (crowding, ice, noise) derive from
    # the same seed per particle.
    run_seed = _seed_or_draw(config.seed)

    section("Building 3D scattering potential")
    # pixel_size/voltage/alpha come from the dataset when cs_path/star_path is
    # set; both extractors return the same 10-tuple, so everything downstream
    # is agnostic to which file format it came from.
    dataset_particles, pixel_size, voltage, alpha = _resolve_imaging_parameters(config)
    # Unused when cs_path/star_path is set, since Cs then comes per particle.
    cs_angstrom = _mm_to_angstrom(config.cs)
    pdbs, potentials, sources, fractions = _mixture(config, pixel_size)

    section("Sampling poses, defocus, and translations")
    n, quats, translations, ctf_params, anisomag = _sample_poses_and_ctf(
        config, dataset_particles, cs_angstrom
    )
    dataset_path = config.cs_path or config.star_path
    if dataset_path is not None:
        console.print(
            f"  Poses and CTF: copied particle for particle from {dataset_path}"
        )
    elif config.orientation_distribution_path is not None:
        console.print(
            "  Orientations: viewing directions resampled from "
            f"{config.orientation_distribution_path}, random in-plane angle; "
            "shifts and CTF sampled from the config"
        )
    else:
        console.print("  Orientations: uniform; shifts and CTF sampled from the config")
    dose = sample_uniform(config.dose, n)
    coincidence_radius = sample_uniform(config.coincidence_radius, n)
    n_frames = _n_frames(config, dose)
    weights, weights_max_frequency = read_dose_weights(
        bundle_from_config(Camera, config, n_frames=n_frames)
    )

    run = _ParticleRun(
        config=config,
        potentials=potentials,
        structure=_assign_structures(n, fractions, run_seed),
        fractions=fractions,
        pixel_size=pixel_size,
        voltage=voltage,
        alpha=alpha,
        molecular_masses=[molecular_mass_from_atoms(p.atomic_numbers) for p in pdbs],
        max_diameter=max(p.max_diameter for p in pdbs),
        poses=Poses(quats, translations, torch.arange(n)),
        ctf=CTF(ctf_params),
        exposure=Exposure(
            dose,
            n_frames=n_frames,
            weights=weights,
            weights_max_frequency=weights_max_frequency,
        ),
        coincidence_radius=coincidence_radius,
        anisomag=anisomag,
        seed=run_seed,
    )
    batchsize = _resolve_batchsize(config, run, devices, n)

    with _tracked_output_dir(config, "particles", is_main=True) as output_dir:
        section(f"Generating images on {', '.join(devices)}")
        if len(devices) > 1:
            images, exitwaves, clean_exitwaves = _generate_sharded(
                run, devices, batchsize, output_dir
            )
        else:
            images, exitwaves, clean_exitwaves = run.generate(
                0, n, devices[0], batchsize, track
            )

        _save_stack(
            config,
            output_dir,
            images,
            exitwaves,
            clean_exitwaves,
            quats,
            translations,
            ctf_params,
            pixel_size,
            voltage,
            alpha,
            dose,
            coincidence_radius,
            True,
            anisomag,
            None if len(sources) == 1 else run.structure.numpy() + 1,
        )
        if len(sources) > 1:
            _save_structures(config, output_dir, run, sources)

    _print_total_time(t_start)


@dataclass(frozen=True)
class _ParticleRun:
    """
    One particle stack's inputs, resolved once and picklable into a worker.

    The templates are held on the host; each device builds its own specimens
    (and ice library) from them, so a worker never re-renders a potential.
    ``structure`` says which template each particle is.
    """

    config: ParticleStackConfig
    potentials: list[torch.Tensor]
    structure: torch.Tensor
    fractions: list[float]
    pixel_size: float
    voltage: float
    alpha: float
    molecular_masses: list[float]
    max_diameter: float
    poses: Poses
    ctf: CTF
    exposure: Exposure
    coincidence_radius: torch.Tensor
    anisomag: torch.Tensor | None
    seed: int

    def specimens(self, device: str, which: list[int]) -> dict[int, Specimen]:
        """
        The templates `which`, with this run's crowding, ice and damage, on `device`.

        They share one ice library and, when crowded, one set of neighbours'
        templates: every structure of the stack, in its share.
        """
        config = self.config
        min_distance = _crowd_min_distance(config.crowd_min_distance, self.max_diameter)
        # A crowd needs every structure on the device, a lone particle its own.
        loaded = which if min_distance is None else range(len(self.potentials))
        bare = {
            k: Specimen(
                self.potentials[k].to(device),
                self.pixel_size,
                molecular_mass=self.molecular_masses[k],
            )
            for k in loaded
        }
        icemaker = _build_icemaker(config, self.pixel_size, device)
        kinds = (
            [(bare[k], self.fractions[k]) for k in range(len(bare))]
            if min_distance is not None and len(self.potentials) > 1
            else []
        )
        return {k: self._dressed(bare[k], min_distance, kinds, icemaker) for k in which}

    def _dressed(
        self,
        specimen: Specimen,
        min_distance: float | None,
        kinds: list[tuple[Specimen, float]],
        icemaker: IceBank | RandomIcemaker | None,
    ) -> Specimen:
        """One template with its neighbours, ice and damage."""
        config = self.config
        if min_distance is not None:
            crowding = bundle_from_config(
                Crowding,
                config,
                prefix="crowd_",
                min_distance=min_distance,
                water_air_interface=config.water_air_interface,
                orientations=(
                    None
                    if config.orientation_distribution_path is None
                    else read_orientations(config.orientation_distribution_path)
                ),
            )
            specimen = specimen.crowd(
                crowding, on_cpu=config.crowd_move_to_cpu, kinds=kinds
            )
        ice = bundle_from_config(
            Ice, config, prefix="ice_", parameterization=config.bulk_scattering_factors
        )
        if icemaker is None:
            # The thickness still sizes the box when there is no ice in it.
            specimen = replace(specimen, ice=ice)
        else:
            specimen = specimen.solvate(ice, icemaker=icemaker)
        if _Microscope.from_config(self.config).damages_specimen:
            specimen = specimen.damage()
        return specimen

    def generate(
        self, start: int, stop: int, device: str, batchsize: int, progress: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Particles ``start`` to ``stop``, and their exit waves when asked.

        Returns
        -------
        images, exitwaves, clean_exitwaves : torch.Tensor or None
            On the host. ``exitwaves`` are on the pixel grid; the clean ones
            are the same specimens with no ice and no damage
            (:meth:`~specter.imaging.Specimen.dry`).
        """
        config = self.config
        structure = self.structure[start:stop]
        present = structure.unique().tolist()
        specimens = self.specimens(device, present)
        specimen = specimens[present[0]]  # they are dressed alike
        propagation = bundle_from_config(Propagation, config, alpha=self.alpha)
        # Settled once, from the specimen as dressed: the clean exit waves of
        # its dry copy are then posed the way the images are, not on the
        # surface the bare copy alone could use.
        propagation = replace(
            propagation,
            rotate_mode=propagation.rotation(
                surface=not specimen.dressing(config.objective_aperture)
            ),
        )
        beam_propagation = asdict(propagation)
        microscope = _Microscope.from_config(config)
        n = stop - start
        images, exitwaves, clean = _HostStack(n), _HostStack(n), _HostStack(n)
        # A batch is of one structure, since its images share a template. Every
        # particle's draws derive from its own index, so what is made when
        # changes no image.
        batches: list[tuple[int, slice | torch.Tensor]] = []
        for k in present:
            if len(present) == 1:
                batches += [
                    (k, slice(lo, min(lo + batchsize, stop)))
                    for lo in range(start, stop, batchsize)
                ]
            else:
                own = (structure == k).nonzero().flatten() + start
                batches += [(k, part) for part in own.split(batchsize)]
        with torch.no_grad():
            for k, i in progress(batches, description="Generating images"):
                specimen = specimens[k]
                dry = specimen.dry() if config.save_clean_exitwaves else None
                at = None if isinstance(i, slice) else i - start
                exposure = self.exposure[i]
                beam = dict(
                    voltage=self.voltage,
                    exposure=exposure,
                    seed=self.seed,
                    objective_aperture=config.objective_aperture,
                    **beam_propagation,
                )
                waves = specimen.scatter(self.poses[i], **beam)
                if config.save_exitwaves:
                    exitwaves.append(waves.pixels(), at)
                if dry is not None:
                    clean.append(dry.scatter(self.poses[i], **beam).pixels(), at)
                counts = microscope.image(
                    waves,
                    self.ctf[i],
                    exposure,
                    coincidence_radius=self.coincidence_radius[i],
                    anisomag=None if self.anisomag is None else self.anisomag[i],
                    seed=self.seed,
                )
                images.append(counts.array, at)
        return (
            images.finish(),
            exitwaves.finish() if config.save_exitwaves else None,
            clean.finish() if config.save_clean_exitwaves else None,
        )


def _shard_worker(
    run: _ParticleRun,
    start: int,
    stop: int,
    device: str,
    batchsize: int,
    path: str,
    threads: int | None,
) -> None:
    """
    Make particles ``start`` to ``stop`` on `device` and save them to `path`.

    Module-level so it survives pickling into a spawned process. Several
    CPU workers split the host's cores rather than each sizing its thread
    pool from the whole machine.
    """
    if threads is not None:
        torch.set_num_threads(threads)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    images, exitwaves, clean = run.generate(
        start, stop, device, batchsize, lambda it, **_: it
    )
    torch.save(
        {
            "ids": torch.arange(start, stop),
            "images": images,
            "exitwaves": exitwaves,
            "clean_exitwaves": clean,
        },
        path,
    )


def _generate_sharded(
    run: _ParticleRun, devices: tuple[str, ...], batchsize: int, output_dir: str
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Split the stack into one contiguous share per device, one worker each.

    Each worker saves its share to ``particle_shard_<k>.pt`` in
    `output_dir`; the shares are read back and stitched in index order by
    :func:`_gather_shards`, which fails on a missing or short share rather
    than returning a smaller stack.
    """
    n = len(run.poses)
    world = min(len(devices), n)
    bounds = [n * k // world for k in range(world + 1)]
    cpu_workers = sum(d == "cpu" for d in devices[:world])
    threads = max(1, (os.cpu_count() or 1) // cpu_workers) if cpu_workers > 1 else None
    os.makedirs(output_dir, exist_ok=True)
    paths = [os.path.join(output_dir, f"particle_shard_{k}.pt") for k in range(world)]
    ctx = multiprocessing.get_context("spawn")
    workers = []
    for k in range(world):
        worker = ctx.Process(
            target=_shard_worker,
            args=(
                run,
                bounds[k],
                bounds[k + 1],
                devices[k],
                batchsize,
                paths[k],
                threads if devices[k] == "cpu" else None,
            ),
        )
        worker.start()
        workers.append(worker)
    for worker in workers:
        worker.join()
    failed = [
        (devices[k], w.exitcode) for k, w in enumerate(workers) if w.exitcode != 0
    ]
    if failed:
        detail = ", ".join(f"{d} (exit {code})" for d, code in failed)
        raise RuntimeError(f"run_particle_stack: worker(s) failed: {detail}")
    return _gather_shards(paths, n)


def _gather_shards(
    paths: list[str], n: int
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Stitch the workers' shares back into one stack in particle order.

    A missing share, or shares that do not cover ``0..n-1`` exactly once,
    is an error, raised before any file is deleted so the shares that did
    arrive are still there to diagnose.
    """
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"particle share(s) never written: {missing}")
    shards = [torch.load(p, weights_only=True) for p in paths]
    ids = torch.cat([s["ids"] for s in shards])
    for s in shards:
        if len(s["images"]) != len(s["ids"]):
            raise RuntimeError(
                "a particle share holds a different number of images and ids"
            )
    if not torch.equal(ids.sort().values, torch.arange(n)):
        raise RuntimeError(
            f"particle shares cover {len(ids)} images, expected 0..{n - 1}"
        )
    order = ids.argsort()

    def stitch(key: str) -> torch.Tensor | None:
        parts = [s[key] for s in shards]
        return None if parts[0] is None else torch.cat(parts)[order]

    result = stitch("images"), stitch("exitwaves"), stitch("clean_exitwaves")
    for p in paths:
        os.remove(p)
    assert result[0] is not None
    return result[0], result[1], result[2]


def _resolve_imaging_parameters(
    config: ParticleStackConfig,
) -> tuple[Any, float, float, float]:
    """
    The dataset's particles when ``cs_path``/``star_path`` is set (else None),
    and the pixel size, voltage and amplitude contrast the run images at,
    which come from that dataset when there is one and from the config
    otherwise.
    """
    dataset_particles = None
    if config.cs_path is not None:
        dataset_particles = extract_parameters_from_csfile(
            config.cs_path, n_particles=config.n_particles
        )
    elif config.star_path is not None:
        dataset_particles = extract_parameters_from_starfile(
            config.star_path, n_particles=config.n_particles
        )

    if dataset_particles is not None:
        pixel_size = dataset_particles[1].item()
        voltage = dataset_particles[0].item()
        alpha = dataset_particles[2].item()
    else:
        pixel_size = config.pixel_size
        voltage = config.voltage
        alpha = config.alpha

    alpha = _absorption_alpha(config, alpha)

    return dataset_particles, pixel_size, voltage, alpha


def _sample_poses_and_ctf(
    config: ParticleStackConfig, dataset_particles: Any, cs_angstrom: float
) -> tuple[
    int, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None
]:
    """
    Poses, translations, CTF terms and anisotropic magnification for every
    particle: taken from the dataset when there is one, sampled from the
    config's ranges otherwise.
    """
    if dataset_particles is not None:
        # Poses/CTF/translations/anisomag come straight from the dataset --
        # dose and coincidence radius aren't recorded in either a CryoSPARC
        # passthrough .cs or a RELION .star, so the caller still samples
        # those two from the config's ranges.
        (
            _,
            _,
            _,
            quats,
            translations,
            ctf_params,
            _scale,
            anisomag,
            _indices,
            _split,
        ) = dataset_particles
        n = quats.shape[0]
    else:
        n = config.n_particles

        if config.orientation_distribution_path is not None:
            quats = rotations.resample_viewing_directions(
                read_orientations(config.orientation_distribution_path), n
            )
        else:
            # random_quaternion squeezes the batch axis at n == 1, returning (4,)
            # rather than (1, 4) -- indexing that per-particle later yields a
            # length-1 vector and roma rejects it. Same guard as CrowdingSimulator
            # and TomogramSpecimenGenerator apply to random_rotation_matrix.
            quats = rotations.random_quaternion(n).reshape(n, 4)

        micrograph, optics_group = _sampled_groups(config, n)

        def draw(value: Any, group: torch.Tensor) -> torch.Tensor:
            """One draw for each group, given to all its particles."""
            return sample_uniform(value, int(group[-1]) + 1)[group]

        defocus_angstrom = draw(config.defocus, micrograph)
        astigmatism_magnitude = draw(config.astigmatism, micrograph)
        dfang = draw(config.astigmatism_angle, micrograph)
        dfv = defocus_angstrom - astigmatism_magnitude
        phaseshift = draw(config.phase_shift_rad, micrograph)
        tiltx = draw(config.tiltx, optics_group)
        tilty = draw(config.tilty, optics_group)
        trefoil1 = draw(config.trefoil1, optics_group)
        trefoil2 = draw(config.trefoil2, optics_group)
        tetrafoil1 = draw(config.tetrafoil1, optics_group)
        tetrafoil2 = draw(config.tetrafoil2, optics_group)
        tetrafoil3 = draw(config.tetrafoil3, optics_group)
        tetrafoil4 = draw(config.tetrafoil4, optics_group)
        ctf_params = {
            "cs": torch.tensor([cs_angstrom] * n),
            "dfu": defocus_angstrom,
            "dfv": dfv,
            "dfang": dfang,
            "phaseshift": phaseshift,
            "tiltx": tiltx,
            "tilty": tilty,
            "trefoil1": trefoil1,
            "trefoil2": trefoil2,
            "tetrafoil1": tetrafoil1,
            "tetrafoil2": tetrafoil2,
            "tetrafoil3": tetrafoil3,
            "tetrafoil4": tetrafoil4,
        }

        anisomag_matrix = (
            config.anisomag_m00,
            config.anisomag_m01,
            config.anisomag_m10,
            config.anisomag_m11,
        )
        anisomag = (
            None
            if anisomag_matrix == (1.0, 0.0, 0.0, 1.0)
            else torch.tensor(
                [
                    [config.anisomag_m00, config.anisomag_m01],
                    [config.anisomag_m10, config.anisomag_m11],
                ]
            )
            .unsqueeze(0)
            .expand(n, 2, 2)
            .contiguous()
        )

        rlnOriginXAngst = 2 * (torch.rand(n) - 0.5) * config.shift
        rlnOriginYAngst = 2 * (torch.rand(n) - 0.5) * config.shift
        translations = torch.stack([rlnOriginXAngst, rlnOriginYAngst], dim=-1)

    return n, quats, translations, ctf_params, anisomag


def _sampled_groups(
    config: ParticleStackConfig, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The micrograph and optics group of each sampled particle, counted from 0.

    Consecutive particles share a micrograph and consecutive micrographs an
    optics group. Without either setting every particle is a group of its own.
    """
    particle = torch.arange(n)
    micrograph = particle // (config.particles_per_micrograph or 1)
    return micrograph, micrograph // (config.micrographs_per_optics_group or 1)


def _recorded_micrographs(config: ParticleStackConfig, n: int) -> np.ndarray | None:
    """Which micrograph each particle is from, or None where nothing says."""
    path = config.cs_path or config.star_path
    if path is None:
        if config.particles_per_micrograph is None:
            return None
        return _sampled_groups(config, n)[0].numpy()
    try:
        return particle_ctf_groups(path, "micrograph")[:n]
    except ValueError:
        return None


def _build_icemaker(
    config: ParticleStackConfig, pixel_size: float, device: str
) -> IceBank | RandomIcemaker | None:
    """The run's icemaker on `device`, where the images are made, or None."""
    ice_model = _ice_model(config)
    ice_nz = compute_nz(config.n_pixels, config.ice_thickness, pixel_size)
    icemaker = resolve_icemaker(
        ice_model,
        pixel_size,
        config.n_pixels,
        ice_nz,
        ice_cache_dir=config.ice_cache_dir,
        parameterization=config.bulk_scattering_factors,
    )
    if icemaker is not None and device != "cpu":
        icemaker = icemaker.to(device)
    return icemaker


def _streams(config: ParticleStackConfig, run: _ParticleRun) -> bool:
    """
    Whether the run's specimens are built a segment at a time under
    multislice (`Specimen._slabs`), which sizes its memory differently.

    The config-level reading of `Specimen._slabs`' conditions: a damaged
    specimen in ice or among neighbours, posed exactly, with one dose for
    every image (`Specimen._can_pose_fields`; the pipeline always has a
    seed); an undamaged one in a column deeper than its box; or a bare
    specimen. An objective aperture under
    ``inelastic_mfp`` filters the whole volume and keeps it whole.
    """
    if config.scattering_model != "multislice" or not Specimen.stream_multislice:
        return False
    if config.objective_aperture is not None and (
        config.absorption_model == "inelastic_mfp"
    ):
        return False
    ice = _ice_model(config) is not None
    crowd = _crowd_min_distance(config.crowd_min_distance, run.max_diameter) is not None
    damaged = _Microscope.from_config(config).damages_specimen
    field = (
        config.absorption_model == "inelastic_mfp"
        and config.inelastic_mfp_specimen is not None
    )
    if not (ice or crowd or damaged):
        return not field
    if not damaged:
        # The undamaged path streams in a column deeper than the box.
        nz = compute_nz(config.n_pixels, config.ice_thickness, run.pixel_size)
        return (
            not field
            and config.ews_curvature_sign == "negative"
            and nz > config.n_pixels
        )
    dose = torch.as_tensor(run.exposure.dose).reshape(-1)
    return (
        (ice or crowd)
        and config.rotate_mode in (None, "exact")
        and bool((dose == dose[0]).all())
    )


def _resolve_batchsize(
    config: ParticleStackConfig, run: _ParticleRun, devices: tuple[str, ...], n: int
) -> int:
    """
    The particles per forward pass: ``config.batchsize``, or for ``"auto"``
    what fits the memory free on the device with the least of it right now,
    from the run's box geometry (see `specter.memory`).
    """
    if config.batchsize != "auto":
        return int(config.batchsize)
    nz = compute_nz(config.n_pixels, config.ice_thickness, run.pixel_size)
    pad_nxy = padded_nxy(config.n_pixels, config.pad_fft)
    ice = _ice_model(config) is not None
    streamed = _streams(config, run)
    sizing_device = min(devices, key=available_memory_bytes)
    batchsize = recommend_batchsize(
        config.n_pixels,
        nz,
        pad_nxy,
        sizing_device,
        n_particles=n,
        oversample=config.oversample,
        ice=ice,
        rotate_mode=config.rotate_mode,
        streamed=streamed,
    )
    peak_gib = (
        estimate_peak_bytes(
            batchsize,
            config.n_pixels,
            nz,
            pad_nxy,
            config.oversample,
            ice,
            config.rotate_mode,
            sizing_device,
            streamed,
        )
        / 1024**3
    )
    free_gib = available_memory_bytes(sizing_device) / 1024**3
    console.print(
        f"  batchsize='auto' -> {batchsize} particle(s) per pass "
        f"(~{peak_gib:.1f} GiB estimated peak, {free_gib:.1f} GiB free "
        f"on {sizing_device})"
    )
    return batchsize


def _save_stack(
    config: ParticleStackConfig,
    output_dir: str,
    images: torch.Tensor,
    exitwaves: torch.Tensor | None,
    clean_exitwaves: torch.Tensor | None,
    quats: torch.Tensor,
    translations: torch.Tensor,
    ctf_params: dict[str, torch.Tensor],
    pixel_size: float,
    voltage: float,
    alpha: float,
    dose: torch.Tensor,
    coincidence_radius: torch.Tensor,
    is_main: bool,
    anisomag: torch.Tensor | None = None,
    classes: np.ndarray | None = None,
) -> None:
    """Normalise the images if asked, then write the ``.mrcs``/``.star`` pair and any exit waves."""
    # --- Post-processing ---
    if is_main:
        section("Post-processing")
    if config.normalize_particles:
        # This pipeline owns the stack. Normalize each independent image in
        # bounded chunks, reusing its storage instead of holding several
        # whole-stack subtraction/division/negation temporaries.
        for start in range(0, len(images), 64):
            chunk = images[start : start + 64]
            normalized, _means, _stds = normalize_particles(chunk)
            chunk.copy_(-normalized)
        particles = images
    else:
        particles = images

    if is_main:
        section("Saving .mrcs + .star")
    create_particle_starfile(
        particles,
        rotations=quats,
        translations=translations,
        ctf_params=ctf_params,
        dx=pixel_size,
        voltage=voltage,
        alpha=alpha,
        filename=config.filename,
        output_dir=output_dir,
        dose_per_angstrom=dose,
        coincidence_radius=coincidence_radius,
        anisomag=anisomag,
        micrographs=_recorded_micrographs(config, len(particles)),
        # Alternating, so that both half-sets have particles of every micrograph.
        halfset=np.arange(len(particles)) % 2 + 1,
        classes=classes,
    )

    if is_main:
        if exitwaves is not None:
            section("Saving exit waves")
            _save_exitwave_pair(
                exitwaves,
                "exitwave",
                output_dir,
                config.filename,
                config.pad_fft,
                config.n_pixels,
                pixel_size,
            )

        if clean_exitwaves is not None:
            section("Saving clean exit waves")
            _save_exitwave_pair(
                clean_exitwaves,
                "clean_exitwave",
                output_dir,
                config.filename,
                config.pad_fft,
                config.n_pixels,
                pixel_size,
            )


def _save_structures(
    config: ParticleStackConfig, output_dir: str, run: _ParticleRun, sources: list[str]
) -> None:
    """
    What a mixed stack is made of: the key to ``rlnClassNumber``, and the maps.

    ``<filename>_structures.json`` names each class's structure, its share and
    its number of particles; ``<filename>_structure_<class>.mrc`` is its
    potential, in volts and in the frame of the poses.
    """
    section("Saving structures")
    counts = torch.bincount(run.structure, minlength=len(sources)).tolist()
    key = []
    for k, source in enumerate(sources):
        name = f"{config.filename}_structure_{k + 1}.mrc"
        write_mrc(os.path.join(output_dir, name), run.potentials[k], run.pixel_size)
        key.append(
            {
                "rlnClassNumber": k + 1,
                "pdb_source": source,
                "fraction": run.fractions[k],
                "particles": counts[k],
                "map": name,
            }
        )
    path = os.path.join(output_dir, f"{config.filename}_structures.json")
    with open(path, "w") as f:
        json.dump({"pdb_frame": config.pdb_frame, "structures": key}, f, indent=2)
    console.print(f"  [green]✓[/green] {path}")
