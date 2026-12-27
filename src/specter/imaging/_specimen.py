"""
`Structure` (an atomic model) and `Specimen` (what the beam passes through).

A `Specimen` is a recipe: a template potential plus what to build around it,
recorded by :meth:`Specimen.crowd`, :meth:`Specimen.solvate` and
:meth:`Specimen.damage`. :meth:`Specimen.scatter` builds each image's own
specimen from it, in the order physics fixes, and propagates the beam through
it. The building is :mod:`specter.imaging._stages`; this module only orders it.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, cast

import roma
import torch

from .. import rotations
from ..aberrations import defocus_midplane_shift
from ..arrays import compute_nz, pad_volume, padded_nxy
from ..cpu_threads import limited_cpu_threads
from ..crowding import (
    CrowdWithDuplicates,
    MixedCrowd,
    rotation_safe_crop,
    support_radius,
    zero_outside_sphere_,
)
from ..ice import IceBank, RandomIcemaker, resolve_icemaker
from ..ice._blend import IceSlabBlender
from ..options import ConvBackend, PotentialMethod, RotateMode, ScatteringFactors
from ..pdb import DEFAULT_PDB_CACHE_DIR, PDB
from ..potential import (
    PotentialBuilder,
    absorption_potential,
    aperture_lowpass,
    apply_dose_damage,
    molecular_mass_from_atoms,
    potential_occupancy,
    template_occupancy_reference,
)
from ..random_seed import derive_seeds
from ..rotations import VolumeRotator, translate_coordinates
from ..rotations._exact import rotate_volumes_exact
from ..scattering import surface_slice_sum
from ..scattering._batch import SlabSource
from ..settings import Crowding, Ice, Optics, Propagation
from . import _stages as stages
from ._data import Exposure, Poses, settings_group
from ._engines import scattering_engine
from ._waves import ExitWave

__all__ = ["Specimen", "Structure"]


def _resolve(p: Propagation, surface: bool) -> Propagation:
    """
    `p` with its rotation mode settled: the one paired with its scattering
    model (`Propagation.rotation`), ``"exact"`` when `surface` is False.
    """
    return replace(p, rotate_mode=p.rotation(surface=surface))


#: How far past the template's support sphere its filtered fields are kept,
#: in Angstrom (:meth:`Specimen._template_fields`). The dose envelope is a
#: stretched exponential in |k|, so its real-space kernel has power-law tails:
#: on a sharp-edged cube at 2 A voxels and 40 e-/A^2, cutting at 10 A left
#: 1.7e-3 of the peak in the image and 20 A left 5.5e-4. Smooth molecules at
#: finer voxels leave less.
_FIELD_MARGIN_ANGSTROM = 20.0


@dataclass(frozen=True)
class Structure:
    """
    An atomic model, to be rendered into a potential.

    Attributes
    ----------
    pdb : PDB
        The parsed model: coordinates, elements and, for Shtyrov factors,
        bonded-species types.
    scattering_factors : str
        The parameterization the model was typed for and renders with.
    """

    pdb: PDB
    scattering_factors: ScatteringFactors = "shtyrov"

    @classmethod
    def from_pdb(
        cls,
        source: str,
        *,
        assembly: bool = True,
        scattering_factors: ScatteringFactors = "shtyrov",
        pdb_cache_dir: str | None = None,
        readd_hydrogens: bool | str = "auto",
        monomer_library_path: str | None = None,
        model: int | None = 0,
    ) -> Structure:
        """
        Read a model from an accession code or a local file.

        Shtyrov factors [1]_ are fitted per bonded species, so the model is
        typed from its bond topology only when they are asked for; the other
        parameterizations are per element.

        Of a file that holds several models, such as an NMR ensemble, the
        first is read; `model` picks another, and None reads them all (see
        :class:`~specter.pdb.PDB`).

        References
        ----------
        .. [1] Shtyrov, A., Wilson, H., Slowik, D., Yamashita, K., Li, J., Wojdyr, M.,
           et al. (2026). Measurement of atomic scattering factors by cryoelectron
           microscopy. *Proceedings of the National Academy of Sciences*, 123(19),
           e2528758123. https://doi.org/10.1073/pnas.2528758123
        """
        pdb = PDB(
            source,
            assembly=assembly,
            pdb_cache_dir=pdb_cache_dir or DEFAULT_PDB_CACHE_DIR,
            compute_atom_species=scattering_factors == "shtyrov",
            readd_hydrogens=readd_hydrogens,
            monomer_library_path=monomer_library_path,
            model=model,
        )
        return cls(pdb, scattering_factors)

    @property
    def molecular_mass(self) -> float:
        """In daltons, hydrogens included."""
        return molecular_mass_from_atoms(self.pdb.atomic_numbers)

    def render(
        self,
        voxel_size: float,
        box: int,
        *,
        method: PotentialMethod = "analytic",
        conv_backend: ConvBackend = "fftconvolve",
        atom_species: list[str] | None = None,
        shtyrov_params_path: str | None = None,
        rcut: float | None = None,
        use_deposited_bfactors: bool = False,
        periodic: bool = False,
        coordinates: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> Specimen:
        """
        The model's potential in a ``box``-voxel cube, as a `Specimen`.

        Rendered on `device` and returned there; the analytic renderer is a
        loop of small ops per atom, an order of magnitude faster on a GPU.
        `coordinates` replaces the model's own, atom for atom (a rotated or
        shifted copy: elements and species keep their order).
        """
        builder = PotentialBuilder(
            box,
            voxel_size,
            self.pdb.atomic_numbers,
            parameterization=self.scattering_factors,
            conv_backend=conv_backend,
            atom_species=atom_species or self.pdb.atom_species,
            shtyrov_params_path=shtyrov_params_path,
            rcut=rcut,
            b_factors=self.pdb.b_factors if use_deposited_bfactors else None,
            periodic=periodic,
        ).to(device)
        with torch.no_grad():
            xyz = self.pdb.coordinates if coordinates is None else coordinates
            V = builder(xyz.to(device), method=method).clone()
        return Specimen(V, voxel_size, molecular_mass=self.molecular_mass)


@dataclass(frozen=True)
class Atoms:
    """
    Atoms rendered afresh at every pose, for a specimen whose coordinates are
    themselves the variable (refined, or differentiated through).

    Attributes
    ----------
    coordinates : torch.Tensor
        ``(n, 3)`` in Angstrom; gradients reach them through the render.
    builder : PotentialBuilder
        Renders them into the specimen's box.
    """

    coordinates: torch.Tensor
    builder: PotentialBuilder


@dataclass(frozen=True)
class Specimen:
    """
    What the beam passes through: a template, and how to build around it.

    A recipe rather than a volume: :meth:`crowd`, :meth:`solvate` and
    :meth:`damage` record what to do, and :meth:`scatter` does it for each
    image, drawing that image's own neighbours and ice. :meth:`plan` lists
    the steps and :meth:`materialize` returns the volumes exactly as they
    would be propagated.

    Attributes
    ----------
    potential : torch.Tensor
        The template's potential, ``(Z, Y, X)``, in volts.
    voxel_size : float
        In Angstrom.
    molecular_mass : float, optional
        In daltons; sets how much ice the template displaces. Without it the
        template is read against protein's mean inner potential.
    crowd_kinds : tuple of (Specimen, float)
        What the neighbours are, and how common each is. Empty, copies of the
        template. Set by :meth:`crowd`.
    crowding : Crowding, optional
        Set by :meth:`crowd`.
    crowd_on_cpu : bool
        Assemble the neighbours on the host, trading speed for device memory.
    ice : Ice, optional
        Set by :meth:`solvate`; its ``thickness`` sets the box depth.
    icemaker : IceBank or RandomIcemaker, optional
        The ice library, resolved once by :meth:`solvate`.
    damaged : bool
        Set by :meth:`damage`.
    absorbs : bool
        Whether the mean-free-path absorption and the objective aperture act;
        cleared by :meth:`dry`.
    """

    potential: torch.Tensor
    voxel_size: float
    molecular_mass: float | None = None
    crowding: Crowding | None = None
    crowd_kinds: tuple[tuple[Specimen, float], ...] = field(default=(), repr=False)
    crowd_on_cpu: bool = False
    ice: Ice | None = None
    icemaker: IceBank | RandomIcemaker | None = field(default=None, repr=False)
    damaged: bool = False
    absorbs: bool = True
    atoms: Atoms | None = field(default=None, repr=False)

    #: Filter the dose envelope and the occupancy once on the template and
    #: pose the results with each image (:meth:`_posed_fields`), rather than
    #: filtering every image's padded canvas. A class switch, not a field:
    #: it changes only how the same volumes are computed, and False keeps the
    #: per-image path for comparison.
    pose_template_fields: ClassVar[bool] = True

    #: Under multislice, build each segment of the volume just before the
    #: beam reaches it and free it after (:meth:`_slabs`), so the posed
    #: specimen, its absorption field, its free fraction and the padded ice
    #: are never held over the full depth. The exit wave is the whole-volume
    #: path's, bit for bit. A class switch for the same reason as
    #: `pose_template_fields`; False keeps the whole-volume path.
    stream_multislice: ClassVar[bool] = True

    @classmethod
    def from_atoms(
        cls,
        coordinates: torch.Tensor,
        atomic_numbers: torch.Tensor,
        voxel_size: float,
        box: int,
        *,
        conv_backend: ConvBackend = "fftconvolve",
        periodic: bool = False,
    ) -> Specimen:
        """
        A specimen rendered from its atoms at every pose.

        The atoms are rotated rather than the potential, so the image is a
        differentiable function of `coordinates`. Bare coordinates carry no
        bonds, so every atom takes its element's scattering factors. The
        unrotated render is the template that crowding copies and that sets
        how much ice the specimen displaces.
        """
        builder = PotentialBuilder(
            box,
            voxel_size,
            atomic_numbers,
            conv_backend=conv_backend,
            periodic=periodic,
        ).to(coordinates.device)
        with torch.no_grad():
            template = builder(coordinates.detach())
        return cls(
            template,
            voxel_size,
            molecular_mass=molecular_mass_from_atoms(atomic_numbers),
            atoms=Atoms(coordinates, builder),
        )

    @property
    def nxy(self) -> int:
        """Lateral size of the box, in voxels."""
        return self.potential.shape[-1]

    @property
    def nz(self) -> int:
        """Depth of the box, grown to hold the ice."""
        thickness = None if self.ice is None else self.ice.thickness
        return compute_nz(self.potential.shape[0], thickness, self.voxel_size)

    def pad_nxy(self, pad_fft: bool) -> int:
        """Lateral size of the propagation box, with an ``nxy // 2`` FFT margin."""
        return padded_nxy(self.nxy, pad_fft)

    def crowd(
        self,
        crowding: Crowding | None = None,
        *,
        on_cpu: bool = False,
        kinds: Sequence[tuple[Specimen, float]] = (),
        **settings: Any,
    ) -> Specimen:
        """
        Pack copies of the template around it, drawn afresh for every image.

        Takes a `Crowding`, or its fields as keywords. ``max_distance_z``
        defaults to the template's own depth, not the ice's: thicker ice is a
        contrast setting, not a denser specimen.

        `kinds` makes the neighbours a mixture: bare specimens with how common
        each is, in the template's box and voxel size. The template itself is
        a neighbour only if it is among them. Under one seed the copies lie at
        the same places in the same orientations whatever the mixture.
        """
        crowding = settings_group(Crowding, crowding, settings)
        if crowding.min_distance is None:
            raise ValueError("crowd() needs min_distance")
        for kind, _ in kinds:
            if (
                kind.potential.shape != self.potential.shape
                or kind.voxel_size != self.voxel_size
            ):
                raise ValueError(
                    "every kind of neighbour needs the template's box and voxel size"
                )
        return replace(
            self, crowding=crowding, crowd_on_cpu=on_cpu, crowd_kinds=tuple(kinds)
        )

    def solvate(
        self,
        ice: Ice | None = None,
        *,
        icemaker: IceBank | RandomIcemaker | None = None,
        **settings: Any,
    ) -> Specimen:
        """
        Embed it in amorphous ice, drawn afresh for every image.

        Takes an `Ice`, or its fields as keywords, and loads the ice library
        here, once. A prebuilt `icemaker` is used as given.
        """
        specimen = replace(self, ice=settings_group(Ice, ice, settings))
        assert specimen.ice is not None
        maker = resolve_icemaker(
            specimen.ice.model,
            self.voxel_size,
            self.nxy,
            specimen.nz,
            ice_cache_dir=specimen.ice.cache_dir,
            icemaker=icemaker,
            parameterization=specimen.ice.parameterization,
            progressbars=False,
        )
        if maker is None:
            raise ValueError("solvate() needs an ice model ('gd' or 'random')")
        if maker.device != self.potential.device:
            maker = maker.to(self.potential.device)
        return replace(specimen, icemaker=maker)

    def damage(self) -> Specimen:
        """
        Apply each exposure's dose envelope to the specimen, before the ice.

        References
        ----------
        .. [1] Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
           single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
           *eLife*, 4, e06980. https://doi.org/10.7554/eLife.06980
        """
        return replace(self, damaged=True)

    def dry(self) -> Specimen:
        """
        The same specimen with no ice, no damage and no absorption, in the
        same box.

        Scattered with the same poses and seed it draws the same neighbours,
        so it is the reference those effects are measured against. Only the
        amplitude contrast (``alpha``) remains, as it does in every image.
        """
        return replace(self, icemaker=None, damaged=False, absorbs=False)

    def to(self, device: torch.device | str) -> Specimen:
        """The same specimen, on `device`."""
        icemaker = None if self.icemaker is None else self.icemaker.to(device)
        potential = self.potential.to(device)
        # The template stays the same tensor among its neighbours' kinds, so
        # that its filtered fields are made once.
        kinds = tuple(
            (
                replace(
                    kind,
                    potential=potential
                    if kind.potential is self.potential
                    else kind.potential.to(device),
                ),
                weight,
            )
            for kind, weight in self.crowd_kinds
        )
        return replace(self, potential=potential, icemaker=icemaker, crowd_kinds=kinds)

    def plan(
        self,
        voltage: float = 300.0,
        *,
        propagation: Propagation | None = None,
        **settings: Any,
    ) -> list[str]:
        """What :meth:`scatter` will do to each image, in order."""
        p = _resolve(
            settings_group(Propagation, propagation, settings), not self.dressing()
        )
        nz, nxy, pad = self.nz, self.nxy, self.pad_nxy(p.pads(False))
        if p.rotate_mode == "surface":
            steps = [
                f"sample the {nxy}^3 template's transform on the posed "
                f"{'plane' if p.scattering_model in ('projection', 'ctf') else 'Ewald surface'}"
            ]
        else:
            steps = [
                f"rotate the {nxy}^3 template to the image's pose ({p.rotate_mode})"
            ]
        steps.append(f"pad to {nz} x {pad} x {pad} voxels")
        if self.crowding is not None:
            steps.append(
                f"crowd: copies {self.crowding.min_distance:.1f} A apart "
                f"({self.crowding.method} placement)"
            )
        if p.absorption_model == "inelastic_mfp":
            steps.append("absorb: mean-free-path field read off the dry specimen")
        if self.damaged:
            steps.append("damage: dose envelope on the specimen and its occupancy")
        if self.icemaker is not None:
            assert self.ice is not None
            steps.append(f"solvate: {self.ice.model} ice, {nz * self.voxel_size:.0f} A")
        k = p.slice_voxels(self.voxel_size)
        steps.append(
            f"scatter: {p.scattering_model} at {voltage:g} kV, "
            f"oversample {p.oversample}, alpha {p.alpha}"
            + (f", {k}-voxel slices" if k > 1 else "")
        )
        return steps

    def materialize(
        self,
        poses: Poses,
        *,
        voltage: float,
        exposure: Exposure | None = None,
        seed: int | None = None,
        objective_aperture: float | None = None,
        propagation: Propagation | None = None,
        **settings: Any,
    ) -> torch.Tensor:
        """
        The volumes :meth:`scatter` would propagate, ``(n, Z, Y, X)``.

        Takes :meth:`scatter`'s arguments and draws the same specimens. An
        unset ``rotate_mode`` is ``"exact"`` for every model, since the posed
        volume is what this returns.
        """
        p = _resolve(settings_group(Propagation, propagation, settings), False)
        return self._volume(poses, voltage, exposure, seed, objective_aperture, p)[0]

    def scatter(
        self,
        poses: Poses,
        *,
        voltage: float,
        exposure: Exposure | None = None,
        seed: int | None = None,
        objective_aperture: float | None = None,
        propagation: Propagation | None = None,
        **settings: Any,
    ) -> ExitWave:
        """
        Build each image's specimen and propagate the beam through it.

        Parameters
        ----------
        poses : Poses
            One pose per image.
        voltage : float
            Accelerating voltage in kV.
        exposure : Exposure, optional
            Required by :meth:`damage` and by ``Ice(motion_variance=...)``.
        seed : int, optional
            Run seed; each image's neighbours and ice are drawn from
            ``(seed, poses.ids[i], stage)``. Default None, the global RNG.
        objective_aperture : float, optional
            Aperture semi-angle in mrad, charged as absorption; requires
            ``absorption_model="inelastic_mfp"``.
        propagation : Propagation, optional
            How the exit wave is computed, or its fields as keywords
            (``scattering_model``, ``alpha``, ``absorption_model``,
            ``oversample``, ``pad_fft``, ...). An unset ``rotate_mode`` is
            paired with ``scattering_model`` (`Propagation.rotation`):
            ``"surface"`` for the single-scatter models, which sample the
            template's transform on the posed surface, and ``"exact"`` for
            multislice and kinematic, which turn the template through its
            transform; ``"exact"`` too for a dressed specimen
            (:meth:`dressing`), which the surface cannot carry. Neither
            interpolates.
        **settings
            `Propagation`'s fields as keywords, from which the group is built
            when `propagation` is not given; passing both raises
            ``TypeError``.

        Returns
        -------
        ExitWave
            On the propagation grid, ``oversample`` times finer than the
            pixels, or on the pixel grid for the models that never leave it.
        """
        p = _resolve(
            settings_group(Propagation, propagation, settings),
            not self.dressing(objective_aperture),
        )
        device = self.potential.device
        uniform = 0.0
        if p.absorption_model == "inelastic_mfp" and p.inelastic_mfp_specimen is None:
            if self.icemaker is not None:
                rates = stages.resolve_removal_mfps(
                    p, Optics(objective_aperture=objective_aperture), voltage
                )
                assert rates is not None
                uniform = absorption_potential(rates.removal("solvent"), voltage)
        pad_nxy = self.pad_nxy(p.pads(False))
        scattering = scattering_engine(
            pad_nxy,
            self.voxel_size,
            voltage,
            p.scattering_model,
            p.klim,
            p.oversample,
            p.ews_curvature_sign,
            self.nz,
            p.alpha,
            uniform,
            str(device),
            p.slice_voxels(self.voxel_size),
        )
        if p.rotate_mode == "surface":
            self._check_surface(objective_aperture)
            spectrum = surface_slice_sum(
                self.potential,
                poses.quaternions,
                poses.shifts,
                pad_nxy=pad_nxy,
                pixel_size=self.voxel_size,
                wavelength=scattering.wavelength,
                ews_curvature_sign=p.ews_curvature_sign,
                flat=p.scattering_model in ("projection", "ctf"),
            )
            wave = scattering.from_slice_sum(spectrum, self.nz)
            del spectrum
        else:
            streamed = self._slabs(
                poses, voltage, exposure, seed, objective_aperture, p
            )
            if streamed is not None:
                slab, cap = streamed
                with cap():
                    wave = scattering.multislice_stream(slab, self.nz, pad_nxy)
                del slab
            else:
                V, v_ab = self._volume(
                    poses, voltage, exposure, seed, objective_aperture, p
                )
                wave = scattering(V, absorption_potential=v_ab)
                del V, v_ab
        linear = p.scattering_model == "ctf"
        has_depth = p.scattering_model not in ("projection", "ctf")
        return ExitWave(
            array=wave,
            pixel_size=self.voxel_size,
            voltage=voltage,
            nxy=self.nxy,
            pad_nxy=pad_nxy,
            oversample=1 if linear else p.oversample,
            defocus_shift=(
                defocus_midplane_shift(self.nz, self.voxel_size) if has_depth else 0.0
            ),
            ids=poses.ids,
            linear=linear,
            alpha=p.alpha,
            damaged=self.damaged,
            solvent_filtered=self._filters_solvent,
        )

    def dressing(self, objective_aperture: float | None = None) -> list[str]:
        """
        What acts on the posed volume, so that it must be formed.

        Crowding, ice, damage, per-image atom rendering and an objective
        aperture each act on the specimen in the beam frame, which
        ``rotate_mode="surface"`` never forms: it samples the bare template's
        transform on the posed surface. An empty list means the surface can
        be sampled.

        Parameters
        ----------
        objective_aperture : float, optional
            The aperture :meth:`scatter` is given, if any.

        Returns
        -------
        list of str
            The names of what is present, for messages.
        """
        dressed = {
            "crowding": self.crowding is not None,
            "ice": self.icemaker is not None,
            "damage": self.damaged,
            "per-image atom rendering": self.atoms is not None,
            "an objective aperture": objective_aperture is not None,
        }
        return [name for name, on in dressed.items() if on]

    def _check_surface(self, objective_aperture: float | None) -> None:
        """Refuse what ``rotate_mode="surface"`` cannot do: it never forms the posed volume."""
        present = self.dressing(objective_aperture)
        if present:
            raise ValueError(
                "rotate_mode='surface' samples the bare template's transform and "
                f"cannot apply {', '.join(present)}, which act on the posed volume; "
                "use rotate_mode='exact', or leave it unset"
            )

    def _volume(
        self,
        poses: Poses,
        voltage: float,
        exposure: Exposure | None,
        seed: int | None,
        objective_aperture: float | None,
        p: Propagation,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Each image's specimen, ``(n, Z, Y, X)``, and its absorption field.

        The order is the one physics fixes: the absorption field and the
        occupancy are read off the dry specimen, the dose envelope acts on
        both before the ice is added so the solvent keeps its structure, and
        the aperture filters what will be propagated.
        """
        stages.check_objective_aperture(p, objective_aperture)
        if (self.damaged or self._filters_solvent) and exposure is None:
            raise ValueError("damage() and Ice(motion_variance=...) need an exposure")
        if p.rotate_mode == "surface":
            raise ValueError(
                "rotate_mode='surface' never forms the posed volume; materialize "
                "it with rotate_mode='real'"
            )
        template, device = self.potential, self.potential.device
        nxy, nz, n = self.nxy, self.nz, len(poses)
        thickness = None if self.ice is None else self.ice.thickness
        nz_t, ny_t, nx_t = template.shape
        rotator = VolumeRotator(
            nz_t, ny_t, nx_t, origin="relion", mode=cast(RotateMode, p.rotate_mode)
        ).to(device)
        crowd = self._build_crowd(p.pads(False))
        if not self.absorbs:
            objective_aperture = None
        rates = (
            stages.resolve_removal_mfps(
                p, Optics(objective_aperture=objective_aperture), voltage
            )
            if self.absorbs
            else None
        )
        doses = None if exposure is None else exposure.doses(n)
        exposure_filter = self._solvent_exposure_filter(exposure, doses)
        reference: list[torch.Tensor] = []  # solved on first use

        def full() -> torch.Tensor:
            # A voxel reading this many volts of specimen is full.
            if not reference:
                volts = template_occupancy_reference(
                    template, self.voxel_size, self.molecular_mass
                )
                reference.append(torch.full((1, 1, 1, 1), volts, device=device))
            return reference[0]

        # With the volume on the device, the CPU work left is the crowd's and
        # the ice's small-op loops, each of which pays torch's per-op sync
        # cost in proportion to the thread pool; capping once here spares
        # their own scoped caps the ~12 ms pool resize each. Nothing else
        # here wants the cap, and resizing costs ~1.5 ms each way per call,
        # a tenth of a small reconstruction step.
        small_ops = crowd is not None or self.icemaker is not None
        cap = (
            limited_cpu_threads()
            if template.is_cuda and small_ops
            else contextlib.nullcontext()
        )
        with cap:
            if self._can_pose_fields(p, seed, exposure, doses):
                assert exposure is not None and doses is not None
                V, v_ab, free = self._posed_fields(
                    poses, p, rotator, rates, exposure, doses, voltage, full(), seed
                )
            else:
                if self.atoms is None:
                    R = roma.unitquat_to_rotmat(poses.quaternions.to(device))
                    T = rotations.translations_angstrom_to_torch(
                        poses.shifts.to(device), nxy, self.voxel_size
                    )
                    V = rotator(template, rotations.build_affine_matrix(R, T))
                else:
                    V = self._render_atoms(poses, device)
                V = pad_volume(
                    V, nxy, nz, thickness, p.pads(False), xy_pad_mode="constant"
                )

                if crowd is not None:
                    stages.crowd_into(
                        V, crowd, derive_seeds(seed, poses.ids, stages.SEED_STAGE_CROWD)
                    )

                v_ab = None
                if rates is not None and rates.inelastic_specimen is not None:
                    with torch.no_grad():
                        v_ab = stages.mfp_absorption_field(
                            V,
                            self.voxel_size,
                            rates,
                            has_solvent=self.icemaker is not None,
                            full_potential=full(),
                        )

                free = None
                if self.damaged:
                    assert exposure is not None and doses is not None
                    pre = exposure.pre_exposure
                    with torch.no_grad():
                        if self.icemaker is not None:
                            free = stages.free_fraction(V, self.voxel_size, full())
                        envelope: dict[str, Any] = dict(
                            weighted=exposure.weighted,
                            voltage=voltage,
                            n_frames=exposure.n_frames,
                            frame_weights=exposure.weights,
                            frame_weights_max_frequency=exposure.weights_max_frequency,
                        )
                        pre_t = 0.0 if pre is None else pre.to(device)
                        V = apply_dose_damage(
                            V, self.voxel_size, doses.to(device), pre_t, **envelope
                        )
                        if free is not None:
                            stages.damaged_free_fraction(
                                free, self.voxel_size, doses, pre_t, **envelope
                            )

            if self.icemaker is not None:
                assert self.ice is not None
                with torch.no_grad():
                    V = stages.solvate(
                        V,
                        self.icemaker,
                        pixel_size=self.voxel_size,
                        nxy=nxy,
                        pad=nxy // 2 if p.pads(False) else 0,
                        full=full(),
                        relax_steps=self.ice.relax_steps,
                        free=free,
                        seeds=derive_seeds(seed, poses.ids, stages.SEED_STAGE_ICE),
                        exposure_filter=exposure_filter,
                    )
                del free

            if objective_aperture is not None:
                with torch.no_grad():
                    V = aperture_lowpass(
                        V, self.voxel_size, objective_aperture, voltage
                    )
        return V, v_ab

    def _slabs(
        self,
        poses: Poses,
        voltage: float,
        exposure: Exposure | None,
        seed: int | None,
        objective_aperture: float | None,
        p: Propagation,
    ) -> tuple[SlabSource, Callable[[], contextlib.AbstractContextManager[Any]]] | None:
        """
        The volume :meth:`_volume` builds, as a source of z-slabs, or None.

        For :meth:`Scattering.multislice_stream
        <specter.scattering.Scattering.multislice_stream>`: each slab is
        built from what the full depth needs only once (the posed template's
        fields in the template's own box, each image's crowd placements and
        its ice canvas), so the padded volume, its absorption field and its
        free fraction exist one slab at a time. Two of :meth:`_volume`'s
        paths are built this way: :meth:`_posed_fields` and its ice, and a
        bare specimen (nothing but the posed template, as a reconstruction
        scatters it, with gradients). Every voxel is computed by the same
        operations as there, so the exit wave is the same bit for bit. The
        per-image filters of the other paths (the dose envelope, the
        occupancy blur, an objective aperture) act across the full depth,
        and those paths return None.

        Returns
        -------
        tuple or None
            ``slab(start, end) -> (V, V_absorption or None)``, and a factory
            of the CPU thread cap the propagation runs under, since the slabs'
            crowd stamping happens inside it.
        """
        if not self.stream_multislice or p.scattering_model != "multislice":
            return None
        if p.rotate_mode == "surface":
            return None
        stages.check_objective_aperture(p, objective_aperture)
        if (self.damaged or self._filters_solvent) and exposure is None:
            raise ValueError("damage() and Ice(motion_variance=...) need an exposure")
        if self.absorbs and objective_aperture is not None:
            return None
        rates = (
            stages.resolve_removal_mfps(p, Optics(), voltage) if self.absorbs else None
        )
        n = len(poses)
        doses = None if exposure is None else exposure.doses(n)
        template, device = self.potential, self.potential.device
        nz_t, ny_t, nx_t = template.shape
        rotator = VolumeRotator(
            nz_t, ny_t, nx_t, origin="relion", mode=cast(RotateMode, p.rotate_mode)
        ).to(device)
        pads = p.pads(False)
        if self._can_pose_fields(p, seed, exposure, doses):
            assert exposure is not None and doses is not None
            small_ops = self.crowding is not None or self.icemaker is not None
            cap = (
                limited_cpu_threads
                if template.is_cuda and small_ops
                else contextlib.nullcontext
            )
            with cap():
                slab = self._posed_slabs(
                    poses, p, rotator, rates, exposure, doses, voltage, seed
                )
            return slab, cap
        no_field = rates is None or rates.inelastic_specimen is None
        if self.damaged or not no_field:
            return None
        if self.icemaker is not None and p.ews_curvature_sign != "negative":
            # The blend runs upwards from z = 0 (`_blended_slabs`), and a
            # positive sign asks for the top slab first.
            return None
        if self.atoms is None:
            R = roma.unitquat_to_rotmat(poses.quaternions.to(device))
            T = rotations.translations_angstrom_to_torch(
                poses.shifts.to(device), self.nxy, self.voxel_size
            )
            X = rotator(template, rotations.build_affine_matrix(R, T))
        else:
            X = self._render_atoms(poses, device)
        if self.crowding is None and self.icemaker is None:

            def bare_slab(start: int, end: int) -> tuple[torch.Tensor, None]:
                return self._padded_rows(X, start, end, pads), None

            return bare_slab, contextlib.nullcontext
        if self.nz <= nz_t:
            # A box-deep column holds nothing the template's own box does not,
            # and building it a chunk at a time costs a few percent (shipped
            # 256 px particle: 0.099 against 0.095 s, same memory); a deeper
            # one is where the full-depth canvas is (512 px in 1250 A of ice:
            # 13.0 against 7.1 GiB, 1.7% more time).
            return None
        cap = limited_cpu_threads if template.is_cuda else contextlib.nullcontext
        with cap(), torch.no_grad():
            slab = self._blended_slabs(X, poses, p, exposure, doses, seed)
        return slab, cap

    def _blended_slabs(
        self,
        X: torch.Tensor,
        poses: Poses,
        p: Propagation,
        exposure: Exposure | None,
        doses: torch.Tensor | None,
        seed: int | None,
    ) -> SlabSource:
        """
        :meth:`_volume`'s undamaged path (the posed template, its neighbours
        and its ice), a slab at a time, upwards from ``z = 0``.

        The whole-volume blend (:func:`stages.solvate
        <specter.imaging._stages.solvate>`) weights each 64-slice chunk of
        ice by an occupancy blurred over a halo of the chunks beside it,
        reading the rows below from the volume it has already iced and
        subtracting the ice it added there (`IceSlabBlender`'s tail). Each
        image's blender is handed here a window of exactly those rows: the
        iced rows it would read below the chunk, kept from the chunk before,
        and the chunk and the halo above it built afresh. Every operand is
        then the whole-volume blend's, so the slabs make up its volume bit
        for bit. The calls must come in ascending order.
        """
        n, nz, nxy = len(poses), self.nz, self.nxy
        pads = p.pads(False)
        device = self.potential.device
        crowd = self._build_crowd(pads)
        placed = (
            []
            if crowd is None
            else stages.crowd_placements(
                crowd, derive_seeds(seed, poses.ids, stages.SEED_STAGE_CROWD), n
            )
        )
        full = torch.full(
            (1, 1, 1, 1),
            template_occupancy_reference(
                self.potential, self.voxel_size, self.molecular_mass
            ),
            device=device,
        )
        ices: list[torch.Tensor] = []
        blenders: list[IceSlabBlender] = []
        if self.icemaker is not None:
            assert self.ice is not None
            ices = stages.draw_exposed_ice(
                self.icemaker,
                pixel_size=self.voxel_size,
                nxy=nxy,
                nz=nz,
                relax_steps=self.ice.relax_steps,
                seeds=derive_seeds(seed, poses.ids, stages.SEED_STAGE_ICE),
                n=n,
                device=device,
                exposure_filter=self._solvent_exposure_filter(exposure, doses),
            )
            blenders = [
                IceSlabBlender(self.voxel_size, full_potential=full) for _ in range(n)
            ]
        chunk = stages.solvate_chunk_slices(self.pad_nxy(pads))
        halo = blenders[0].halo if blenders else 0
        ridx = stages.reflect_index(nxy, nxy // 2, device) if pads else None

        def pristine(lo: int, hi: int) -> torch.Tensor:
            out = self._padded_rows(X, lo, hi, pads)
            if crowd is not None:
                for i in range(n):
                    crowd.stamp_rows(out[i], lo, placed[i])
            return out

        made = 0  # slices built so far
        below = X.new_zeros(n, 0, *([self.pad_nxy(pads)] * 2))  # iced rows under `made`
        ready: list[torch.Tensor] = []  # built, not yet handed out

        def build_chunk() -> None:
            nonlocal made, below
            a, b = made, min(made + chunk, nz)
            if not blenders:
                ready.append(pristine(a, b))
                made = b
                return
            lo, hi = max(0, a - halo), min(nz, b + halo)
            window = pristine(a, hi)
            if a > lo:
                window = torch.cat([below[:, below.shape[1] - (a - lo) :], window], 1)
            for i, (ice, blender) in enumerate(zip(ices, blenders)):
                slab = ice[:, a:b]
                if ridx is not None:
                    slab = slab.index_select(-2, ridx).index_select(-1, ridx)
                else:
                    slab = slab.clone()
                blender.add(window[i : i + 1], slab, a - lo, b - lo)
            iced = window[:, a - lo : b - lo]
            if halo <= b - a:
                below = iced[:, (b - a) - halo :]
            else:
                below = torch.cat([below, iced], 1)[:, -halo:]
            ready.append(iced)
            made = b

        handed = 0

        def slab(start: int, end: int) -> tuple[torch.Tensor, None]:
            nonlocal handed
            if start != handed:
                raise RuntimeError("the blended slabs must be read in ascending order")
            with torch.no_grad():
                while made < end:
                    build_chunk()
                rows = ready[0] if len(ready) == 1 else torch.cat(ready, 1)
                first = made - rows.shape[1]
                out = rows[:, start - first : end - first]
                ready[:] = [rows[:, end - first :]] if made > end else []
            handed = end
            return out, None

        return slab

    def _padded_rows(
        self, X: torch.Tensor, start: int, end: int, pad_fft: bool
    ) -> torch.Tensor:
        """
        Slices ``start`` to ``end`` of :func:`~specter.arrays.pad_volume`'s
        canvas for the posed box `X`, ``(B, end - start, Y, X)``.

        The same zeros and copies `pad_volume` makes, through ``F.pad`` so
        that gradients reach `X`.
        """
        thickness = None if self.ice is None else self.ice.thickness
        front = (self.nz - self.nxy) // 2 if thickness is not None else 0
        off = self.nxy // 2 if pad_fft else 0
        lo, hi = max(start, front), min(end, front + X.shape[1])
        if lo >= hi:
            size = self.pad_nxy(pad_fft)
            return X.new_zeros(X.shape[0], end - start, size, size)
        return torch.nn.functional.pad(
            X[:, lo - front : hi - front],
            (off, off, off, off, lo - start, end - hi),
        )

    def _posed_slabs(
        self,
        poses: Poses,
        p: Propagation,
        rotator: VolumeRotator,
        rates: stages.RemovalMFPs | None,
        exposure: Exposure,
        doses: torch.Tensor,
        voltage: float,
        seed: int | None,
    ) -> SlabSource:
        """
        :meth:`_posed_fields` followed by the ice, a slab at a time.

        The template's fields are posed in the template's box and each
        image's crowd placements drawn, field by field in
        :meth:`_posed_fields`'s order and from the same seeds; each image's
        ice is drawn and exposure-filtered whole (:func:`stages.draw_exposed_ice
        <specter.imaging._stages.draw_exposed_ice>`). A slab then pads its
        rows of each posed field, stamps the copies' rows into them
        (:meth:`CrowdWithDuplicates.stamp_rows
        <specter.crowding.CrowdWithDuplicates.stamp_rows>`) and blends in its
        rows of ice, all elementwise from there.
        """
        device = self.potential.device
        pre = exposure.pre_exposure
        pre_f = 0.0 if pre is None else float(torch.as_tensor(pre).reshape(-1)[0])
        absorbs = rates is not None and rates.inelastic_specimen is not None
        full = template_occupancy_reference(
            self.potential, self.voxel_size, self.molecular_mass
        )
        fields_of = functools.partial(
            Specimen._template_fields,
            exposure=exposure,
            dose=float(doses[0]),
            pre=pre_f,
            voltage=voltage,
            full=float(torch.full((1,), full).reshape(-1)[0]),
            need_occupancy=absorbs,
            need_free=self.icemaker is not None,
        )
        damaged, occupancy, damaged_occupancy = fields_of(self)
        R = roma.unitquat_to_rotmat(poses.quaternions.to(device))
        T = rotations.translations_angstrom_to_torch(
            poses.shifts.to(device), self.nxy, self.voxel_size
        )
        affine = rotations.build_affine_matrix(R, T)
        pads = p.pads(False)
        n = len(poses)
        crowd_seeds = (
            None
            if self.crowding is None
            else derive_seeds(seed, poses.ids, stages.SEED_STAGE_CROWD)
        )
        Crowd = CrowdWithDuplicates | MixedCrowd | None
        Posed = tuple[torch.Tensor, Crowd, list[Any]]

        def place(which: int) -> tuple[Crowd, list[Any]]:
            crowd = self._build_crowd(
                pads, lambda s: cast(torch.Tensor, fields_of(s)[which])
            )
            placed = (
                [] if crowd is None else stages.crowd_placements(crowd, crowd_seeds, n)
            )
            return crowd, placed

        with torch.no_grad():
            # Each with its place in `_template_fields`' result.
            crops = [
                (which, f)
                for which, f in (
                    (1, occupancy if absorbs else None),
                    (2, damaged_occupancy),
                    (0, damaged),
                )
                if f is not None
            ]
            # One exact rotation for every field: the NUFFT's points are set
            # once per pose rather than once per field, and each field comes
            # out as its own rotation would give it.
            posed = rotate_volumes_exact(
                [self._uncropped(c) for _, c in crops],
                affine,
                eps=rotator.tolerance,
                align_corners=rotator.align_corners,
            )
            fields = {
                which: (X, *place(which))
                for (which, _), X in zip(crops, posed, strict=True)
            }
            del posed
            occ = None if not absorbs else fields[1]
            fre = None if damaged_occupancy is None else fields[2]
            dam = fields[0]
            del fields
            ices = None
            if self.icemaker is not None:
                assert self.ice is not None
                ices = stages.draw_exposed_ice(
                    self.icemaker,
                    pixel_size=self.voxel_size,
                    nxy=self.nxy,
                    nz=self.nz,
                    relax_steps=self.ice.relax_steps,
                    seeds=derive_seeds(seed, poses.ids, stages.SEED_STAGE_ICE),
                    n=n,
                    device=device,
                    exposure_filter=self._solvent_exposure_filter(exposure, doses),
                )

        def build(posed: Posed, start: int, end: int) -> torch.Tensor:
            X, crowd, placed = posed
            out = self._padded_rows(X, start, end, pads)
            if crowd is not None:
                for i in range(len(out)):
                    crowd.stamp_rows(out[i], start, placed[i])
            return out

        def slab(start: int, end: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            with torch.no_grad():
                v_ab = None
                if occ is not None:
                    assert rates is not None
                    v_ab = stages.mfp_absorption_from_occupancy(
                        build(occ, start, end).clamp_(0.0, 1.0),
                        rates,
                        has_solvent=self.icemaker is not None,
                    )
                occupied = None if fre is None else build(fre, start, end)
                V = build(dam, start, end)
                if ices is not None:
                    assert occupied is not None
                    stages.solvate_occupied_slab(
                        V,
                        ices,
                        start,
                        pixel_size=self.voxel_size,
                        nxy=self.nxy,
                        pad=self.nxy // 2 if pads else 0,
                        occupancy=occupied,
                    )
                del occupied
            return V, v_ab

        return slab

    def _can_pose_fields(
        self,
        p: Propagation,
        seed: int | None,
        exposure: Exposure | None,
        doses: torch.Tensor | None,
    ) -> bool:
        """
        Whether :meth:`_posed_fields` gives what the per-image filters give.

        It needs a damaged specimen rendered from a template and dressed with
        ice or neighbours (the case it speeds up: otherwise the posed volume
        is the template's own box and filtering it costs what filtering the
        template does), the exact rotation, which commutes with the isotropic
        filters it moves onto the template, one dose and pre-exposure for
        every image, so the template is filtered once, and a seed when there
        are neighbours, so that each field's copies are drawn at the same
        places.
        """
        if not self.pose_template_fields or not self.damaged:
            return False
        if self.icemaker is None and self.crowding is None:
            return False
        if self.atoms is not None or p.rotate_mode != "exact":
            return False
        if self.crowding is not None and seed is None:
            return False
        if exposure is None or doses is None or len(doses) == 0:
            return False
        if not bool((doses == doses[0]).all()):
            return False
        pre = exposure.pre_exposure
        if pre is not None:
            pre_t = torch.as_tensor(pre).reshape(-1)
            if not bool((pre_t == pre_t[0]).all()):
                return False
        return True

    def _template_fields(
        self,
        exposure: Exposure,
        dose: float,
        pre: float,
        voltage: float,
        full: float,
        need_occupancy: bool,
        need_free: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        The damaged potential, occupancy and damaged occupancy of the template.

        The occupancy is left unclamped, so the fields of a molecule and its
        neighbours sum to the field of their sum before the one clamp each
        image takes. The damaged occupancy is clamped before it is filtered,
        as :func:`~specter.imaging._stages.damaged_free_fraction` clamps
        before it filters; summing those differs from the per-image result
        only where two molecules' clamped interiors overlap. Each field is
        cut to the template's support sphere widened by
        `_FIELD_MARGIN_ANGSTROM`, since the dose envelope's transform spreads
        a trace of every field over the whole box and the crowd's crop
        (:func:`~specter.crowding.rotation_safe_crop`) would then have nothing
        to cut. Cached on the specimen for the run.
        """
        weights = exposure.weights
        key = (
            dose,
            pre,
            voltage,
            full,
            exposure.weighted,
            exposure.n_frames,
            None if weights is None else weights.data_ptr(),
            exposure.weights_max_frequency,
            self.potential.data_ptr(),
            need_occupancy,
            need_free,
        )
        cached = self.__dict__.get("_template_fields_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        envelope: dict[str, Any] = dict(
            weighted=exposure.weighted,
            voltage=voltage,
            n_frames=exposure.n_frames,
            frame_weights=weights,
            frame_weights_max_frequency=exposure.weights_max_frequency,
        )
        template = self.potential
        radius = support_radius(template)
        margin = math.ceil(_FIELD_MARGIN_ANGSTROM / self.voxel_size)
        with torch.no_grad():
            damaged = apply_dose_damage(
                template.clone(), self.voxel_size, dose, pre, **envelope
            )
            occupancy = damaged_occupancy = None
            if need_occupancy or need_free:
                occupancy = potential_occupancy(
                    template, self.voxel_size, full_potential=full, clamp=False
                )
            if need_free:
                assert occupancy is not None
                damaged_occupancy = apply_dose_damage(
                    occupancy.clamp(0.0, 1.0), self.voxel_size, dose, pre, **envelope
                )
            if not need_occupancy:
                occupancy = None
            if radius >= 0:
                for f in (damaged, occupancy, damaged_occupancy):
                    if f is not None:
                        zero_outside_sphere_(f, radius + margin)
        # Held cropped to that sphere: at an 800-voxel box the three whole
        # fields are 6 GB beside canvases that already fill the device.
        fields = tuple(
            None if f is None else rotation_safe_crop(f).contiguous()
            for f in (damaged, occupancy, damaged_occupancy)
        )
        del damaged, occupancy, damaged_occupancy
        object.__setattr__(self, "_template_fields_cache", (key, fields))
        return fields  # type: ignore[return-value]

    def _uncropped(self, crop: torch.Tensor) -> torch.Tensor:
        """A centred crop of the template's box, back in a zeroed box of its shape."""
        shape = self.potential.shape
        out = crop.new_zeros(shape)
        starts = [(n - c) // 2 for n, c in zip(shape, crop.shape)]
        out[
            starts[0] : starts[0] + crop.shape[0],
            starts[1] : starts[1] + crop.shape[1],
            starts[2] : starts[2] + crop.shape[2],
        ] = crop
        return out

    def _posed_fields(
        self,
        poses: Poses,
        p: Propagation,
        rotator: VolumeRotator,
        rates: stages.RemovalMFPs | None,
        exposure: Exposure,
        doses: torch.Tensor,
        voltage: float,
        full: torch.Tensor,
        seed: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        The damaged volume, absorption field and damaged free fraction of
        each image, from the template's fields posed with it.

        What the per-image path filters on every image's padded canvas (the
        dose envelope and the occupancy blur, each over the full ice depth)
        is filtered once on the template by :meth:`_template_fields`. Each
        field is then rotated to the image's pose and its neighbours are
        stamped from the same field, drawn from the same seed and hence at the
        same places. Both filters are isotropic and linear, so they commute
        with the rotation and with the sum over copies, up to the
        interpolation of the stamped copies and the overlaps noted in
        :meth:`_template_fields`.
        """
        pre = exposure.pre_exposure
        pre_f = 0.0 if pre is None else float(torch.as_tensor(pre).reshape(-1)[0])
        absorbs = rates is not None and rates.inelastic_specimen is not None
        fields_of = functools.partial(
            Specimen._template_fields,
            exposure=exposure,
            dose=float(doses[0]),
            pre=pre_f,
            voltage=voltage,
            full=float(full.reshape(-1)[0]),
            need_occupancy=absorbs,
            need_free=self.icemaker is not None,
        )
        _, occupancy, damaged_occupancy = fields_of(self)
        device = self.potential.device
        R = roma.unitquat_to_rotmat(poses.quaternions.to(device))
        T = rotations.translations_angstrom_to_torch(
            poses.shifts.to(device), self.nxy, self.voxel_size
        )
        affine = rotations.build_affine_matrix(R, T)
        thickness = None if self.ice is None else self.ice.thickness
        crowd_seeds = (
            None
            if self.crowding is None
            else derive_seeds(seed, poses.ids, stages.SEED_STAGE_CROWD)
        )

        def posed(which: int) -> torch.Tensor:
            # The rotator was built for the template's shape, so the image's
            # own copy is turned in the whole box; the box is freed before the
            # neighbours are stamped from the crop, which the crowd would cut
            # anyway (an 800-voxel box is 2 GB at that peak).
            field = self._uncropped(cast(torch.Tensor, fields_of(self)[which]))
            X = rotator(field, affine)
            del field
            X = pad_volume(
                X, self.nxy, self.nz, thickness, p.pads(False), xy_pad_mode="constant"
            )
            crowd = self._build_crowd(
                p.pads(False), lambda s: cast(torch.Tensor, fields_of(s)[which])
            )
            if crowd is not None:
                stages.crowd_into(X, crowd, crowd_seeds)
            del crowd
            return X

        with torch.no_grad():
            v_ab = None
            if absorbs:
                assert occupancy is not None and rates is not None
                v_ab = stages.mfp_absorption_from_occupancy(
                    posed(1).clamp_(0.0, 1.0),
                    rates,
                    has_solvent=self.icemaker is not None,
                )
            free = None
            if damaged_occupancy is not None:
                free = posed(2).neg_().add_(1.0).clamp_(0.0, 1.0).to(torch.float16)
        V = posed(0)
        return V, v_ab, free

    def _render_atoms(self, poses: Poses, device: torch.device) -> torch.Tensor:
        """
        The atoms at each pose, rendered, ``(n, Z, Y, X)``.

        The inverse rotation applied to the atoms, then the shift subtracted
        in the lab frame: the same origin-offset semantics the volume path
        gets from :func:`~specter.rotations.build_affine_matrix`.
        """
        atoms = cast(Atoms, self.atoms)
        R = roma.unitquat_to_rotmat(poses.quaternions.to(device)).transpose(-2, -1)
        coordinates = atoms.coordinates.to(device)
        rotated = torch.einsum(
            "bij,bkj->bki", R, coordinates.unsqueeze(0).expand(len(R), -1, 3)
        )
        moved = translate_coordinates(rotated, poses.shifts.to(device), inverse=True)
        V = atoms.builder.to(device)(moved)
        return V if V.ndim == 4 else V.unsqueeze(0)

    @property
    def _filters_solvent(self) -> bool:
        return (
            self.icemaker is not None
            and self.ice is not None
            and self.ice.motion_variance is not None
        )

    def _build_crowd(
        self,
        pad_fft: bool,
        template_of: Callable[[Specimen], torch.Tensor] = lambda s: s.potential,
    ) -> CrowdWithDuplicates | MixedCrowd | None:
        """
        The neighbours' stage, or None. ``template_of`` says which of a
        specimen's fields is stamped: its potential, or a filtered field of it.
        """
        c = self.crowding
        if c is None:
            return None

        def build(template: torch.Tensor) -> CrowdWithDuplicates:
            return CrowdWithDuplicates(
                template,
                self.voxel_size,
                cast(float, c.min_distance),
                nxy_out=self.pad_nxy(pad_fft),
                nz_out=self.nz,
                max_distance_z=(
                    c.max_distance_z
                    if c.max_distance_z is not None
                    else self.potential.shape[0] * self.voxel_size
                ),
                # Stated rather than left to the crowd's default, which reads the
                # template's size: :meth:`_posed_fields` hands it a cropped field.
                max_distance_xy=(
                    c.max_distance_xy
                    if c.max_distance_xy is not None
                    else self.potential.shape[0] * self.voxel_size
                    + cast(float, c.min_distance)
                ),
                method=c.method,
                n_points=c.n_points if c.n_points is not None else torch.inf,
                seed=c.seed,
                move_to_cpu=self.crowd_on_cpu,
                progressbars=False,
                chunk_size=c.chunk_size,
                water_air_interface=c.water_air_interface,
                sigma_frac=c.sigma_frac,
                peak_amplitude=c.peak_amplitude,
                baseline=c.baseline,
                orientations=c.orientations,
            ).to(self.potential.device)

        if not self.crowd_kinds:
            return build(template_of(self))
        kinds = [
            self if kind.potential is self.potential else kind
            for kind, _ in self.crowd_kinds
        ]
        return MixedCrowd(
            [build(template_of(kind)) for kind in kinds],
            [weight for _, weight in self.crowd_kinds],
        )

    def _solvent_exposure_filter(
        self, exposure: Exposure | None, doses: torch.Tensor | None
    ) -> Any:
        if not self._filters_solvent:
            return None
        assert self.ice is not None and exposure is not None and doses is not None
        if not torch.allclose(doses, doses[0].expand_as(doses)):
            raise ValueError(
                "Ice(motion_variance=...) needs one dose for every image: the "
                "exposure filter acts on a whole batch's ice canvas at once"
            )
        return stages.solvent_exposure_filter(
            self.ice, exposure, self.voxel_size, float(doses[0])
        )
