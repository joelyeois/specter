"""
Add ice into a scattering-potential volume one z-slab at a time.

The one rule every ice integration point shares: a voxel takes ice in
proportion to the fraction of it not already occupied, read off the
potential by :func:`~specter.potential.potential_occupancy`. Doing that a
slab at a time bounds memory, and it has one subtlety, which is why the
bookkeeping lives here rather than at each of its call sites
(``imaging._stages.solvate``, :func:`~specter.ice.blend_ice_into_volume`
and its host-volume branch).

The occupancy blur reads a halo of slices beyond its slab. On the low side
that halo overlaps the previous slab, which has already had its ice added:
read directly, it would show inflated potential, infer a fuller voxel, and
starve every slab boundary of ice. So the weighted ice added to the last
``halo`` slices is kept and subtracted back, which recovers the pristine
potential for exactly the slab-sized copy the blur reads. Without the halo
at all, every slab boundary would be an edge the blur sees, printed into
the ice as a seam.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import torch

from ..potential import (
    FULL_OCCUPANCY_POTENTIAL_V,
    WATER_COARSE_GRAIN_SIGMA_ANGSTROM,
    occupancy_blur_halo_voxels,
    potential_occupancy,
    potential_occupancy_slabs,
)
import math
import numpy as np
import torch.nn.functional as F
from typing import TYPE_CHECKING
from ..arrays import soft_voxelize_coordinates_into
from ..fft import spatial_convolve3d_same
from ._bank import IceBank
from ._helpers import GridSize
from ._tiling import _SLAB_SPLAT_ATOMS, _TileLayers
from ._random import RandomIcemaker
from specter.options import IceModel, ScatteringFactors

if TYPE_CHECKING:
    from ._profile import IceProfile


@dataclass(frozen=True)
class AbsorptionTarget:
    r"""
    The mean-free-path absorption field an ice blend writes as it goes.

    The blend reads the occupancy of the dry specimen slab by slab, which is
    exactly the material fraction
    :func:`~specter.potential.inelastic_absorption_potential` needs. Writing
    the field from that same read keeps specimen and solvent absorbing in
    the voxels that hold them, and costs no second pass over the volume.

    Each voxel receives

    .. math:: o\,V_{spec} + (1 - o)\,w\,V_{solv},

    with :math:`o` the occupancy and :math:`w` the ice's presence: the
    :class:`~specter.ice.IceProfile` window, or 1 when ice fills the box.
    Without a profile this is ``inelastic_absorption_potential``'s field.

    Attributes
    ----------
    out : torch.Tensor
        Destination, the shape of the blended volume, on any device. Written
        a slab at a time.
    specimen : float
        Absorption potential of fully occupied material, in volts.
    solvent : float
        Absorption potential of the ice, in volts.
    """

    out: torch.Tensor
    specimen: float
    solvent: float

    def write(
        self,
        occupancy: torch.Tensor,
        start: int,
        end: int,
        window: torch.Tensor | None = None,
    ) -> None:
        """
        Write the field for slices ``[start, end)`` from their occupancy.

        Parameters
        ----------
        occupancy : torch.Tensor
            Occupancy of the dry specimen over the slab, ``(B, end - start,
            Y, X)``, in [0, 1]. Not modified.
        start, end : int
            The slab's z range.
        window : torch.Tensor or None, optional
            The ice's presence over the slab, broadcastable to `occupancy`.
            None when ice fills the box.
        """
        if window is None:
            field = occupancy * (self.specimen - self.solvent) + self.solvent
        else:
            field = occupancy * self.specimen + (1.0 - occupancy) * (
                window * self.solvent
            )
        # copy_ converts dtype and device straight into the destination: a
        # `.to()` first would land the slab in a fresh host buffer, whose
        # page faults cost ten times the copy itself.
        self.out[:, start:end].copy_(field)


class IceSlabBlender:
    """
    Blend unweighted ice slabs into a volume, in ascending z order.

    Parameters
    ----------
    voxel_size : float
        Voxel size in Å.
    full_potential : float or torch.Tensor, optional
        Potential of a fully occupied voxel, forwarded to
        :func:`~specter.potential.potential_occupancy`. A tensor
        broadcastable to ``(B, 1, 1, 1)`` carries a per-image scale.
        Default :data:`~specter.potential.FULL_OCCUPANCY_POTENTIAL_V`.
    sigma_angstrom : float, optional
        Coarse-graining length in Å of the occupancy blur. Default
        :data:`~specter.potential.WATER_COARSE_GRAIN_SIGMA_ANGSTROM`.

    Notes
    -----
    One instance per volume: it holds the tail of ice added to the last
    slab, so :meth:`add` must be called for consecutive slabs from ``z = 0``
    upwards, each ending where the next begins.
    """

    def __init__(
        self,
        voxel_size: float,
        full_potential: float | torch.Tensor = FULL_OCCUPANCY_POTENTIAL_V,
        sigma_angstrom: float = WATER_COARSE_GRAIN_SIGMA_ANGSTROM,
    ) -> None:
        self.voxel_size = voxel_size
        self.full_potential = full_potential
        self.sigma_angstrom = sigma_angstrom
        self.halo = occupancy_blur_halo_voxels(voxel_size, sigma_angstrom)
        self._tail: torch.Tensor | None = None

    def add(
        self,
        V: torch.Tensor,
        ice: torch.Tensor,
        start: int,
        end: int,
        free: torch.Tensor | None = None,
        absorption: AbsorptionTarget | None = None,
        window: torch.Tensor | None = None,
        scratch: bool = False,
    ) -> None:
        """
        Weight `ice` by the free fraction of ``V[:, start:end]`` and add it.

        Parameters
        ----------
        V : torch.Tensor
            The volume, ``(B, Z, Y, X)``, on any device; slices before
            `start` have already received their ice. Modified in place.
        ice : torch.Tensor
            Unweighted ice for the slab, ``(B, end - start, Y, X)``, on the
            device the blend should run on. Weighted in place.
        start, end : int
            The slab's z range in `V`.
        free : torch.Tensor or None, optional
            Precomputed free fraction, ``1 - occupancy``, for the whole
            volume. When given, this slab's weights are read from it and `V`
            is not consulted for occupancy at all, which lets a caller take
            occupancy from a volume other than the one being blended into:
            the undamaged specimen, when the dose envelope has since been
            applied to it. Any dtype; cast per slab.
        absorption : AbsorptionTarget or None, optional
            Also write the mean-free-path absorption field for the slab, from
            the same occupancy that weights the ice. Default None.
        window : torch.Tensor or None, optional
            The ice's presence over the slab (the profile window `ice` has
            already been multiplied by), read only by `absorption`. None when
            ice fills the box.
        scratch : bool, optional
            `V` is on `ice`'s device, and its slices outside ``[start, end)``
            are not needed after this call: the blur reads `V` itself, and
            those below the slab are overwritten, instead of from a copy of
            the slab and its halo. Default False.
        """
        nz = V.shape[1]
        if free is not None:
            free_slab = free[:, start:end].to(ice.device, ice.dtype)
            if absorption is not None:
                absorption.write(1.0 - free_slab, start, end, window)
            ice.mul_(free_slab)
            if V.device == ice.device:
                V[:, start:end].add_(ice)
            else:
                V[:, start:end].add_(ice.to(V.device))
            return
        lo, hi = max(0, start - self.halo), min(nz, end + self.halo)
        # A copy on the compute device: the blur must read the pristine
        # potential, and the subtraction below must not touch `V`.
        if scratch and V.device != ice.device:
            raise ValueError("scratch=True needs V on the ice's device")
        src = V[:, lo:hi] if scratch else V[:, lo:hi].to(ice.device, copy=True)
        if lo < start:
            assert self._tail is not None
            src[:, : start - lo] -= self._tail[:, -(start - lo) :]
        core = slice(start - lo, start - lo + (end - start))
        occ = potential_occupancy(
            src,
            self.voxel_size,
            sigma_angstrom=self.sigma_angstrom,
            full_potential=self.full_potential,
        )[:, core]
        if absorption is not None:
            absorption.write(occ, start, end, window)
        # In place, and reusing `occ`: `(1 - occ).clamp(0, 1)` would
        # allocate two more slabs to produce a value consumed once.
        ice.mul_(occ.neg_().add_(1.0).clamp_(0.0, 1.0))
        if V.device == ice.device:
            V[:, start:end].add_(ice)
        else:
            # Written straight into the host volume: `.to(V.device)` would
            # first land the slab in a freshly allocated host buffer, and
            # faulting in its pages cost 0.3 s per 4096-pixel slab, ten
            # times the copy (19 of a micrograph's 92 s).
            V[:, start:end].copy_(src[:, core] + ice)
        del src, occ
        if self.halo > 0:
            # Running tail of the last `halo` weighted slices, across as many
            # previous slabs as the halo spans: a slab can be narrower than
            # the halo on a very large canvas.
            tail = ice if self._tail is None else torch.cat([self._tail, ice], dim=1)
            self._tail = tail[:, -self.halo :].clone()
            del tail


def resolve_icemaker(
    ice_model: IceModel | None,
    voxel_size: float,
    nxy: GridSize,
    nz: int,
    ice_cache_dir: str | None = None,
    icemaker: "IceBank | RandomIcemaker | None" = None,
    parameterization: ScatteringFactors = "kirkland",
    progressbars: bool = True,
) -> "IceBank | RandomIcemaker | None":
    """
    Resolve the ``ice_model``/``icemaker``/``ice_cache_dir`` kwargs shared
    across :class:`~specter.specimen.MicrographSpecimenGenerator`,
    :meth:`~specter.imaging.Specimen.solvate`,
    :meth:`~specter.imaging.Sample.prepare` and
    :meth:`~specter.imaging.Sample.tilt_series` into a concrete icemaker
    instance (or ``None`` if ice is disabled).

    Parameters
    ----------
    ice_model : str or None
        ``'gd'`` (:class:`IceBank`), ``'random'`` (:class:`RandomIcemaker`),
        ``'none'`` or ``None`` (no ice). Ignored when ``icemaker`` is given.
    voxel_size : float
        Voxel size in Å, used to construct a fresh ``RandomIcemaker``.
    nxy : int or sequence of int
        XY size in voxels, or ``(ny, nx)`` for a volume that is not square,
        used to construct a fresh ``RandomIcemaker``.
    nz : int
        Z size in voxels, used to construct a fresh ``RandomIcemaker``.
    ice_cache_dir : str, optional
        Cache directory forwarded to a fresh ``IceBank``.
    icemaker : IceBank or RandomIcemaker, optional
        A pre-built icemaker to reuse as-is. When given, ``ice_model`` and
        ``ice_cache_dir`` are ignored.
    parameterization : str, optional
        Atomic potential parameterization for a freshly-built icemaker's
        kernel: ``'kirkland'``, ``'lobato'``, or ``'shtyrov'``. Default
        ``'kirkland'``. Ignored when ``icemaker`` is given.
    progressbars : bool, optional
        Forwarded to a freshly-built icemaker's own ``progressbars``.
        Default True. Ignored when ``icemaker`` is given.

    Returns
    -------
    IceBank or RandomIcemaker or None
    """
    if icemaker is not None:
        return icemaker
    if ice_model is None or ice_model == "none":
        return None
    if ice_model == "gd":
        return IceBank(
            cache_dir=ice_cache_dir,
            parameterization=parameterization,
            progressbars=progressbars,
        )
    if ice_model == "random":
        return RandomIcemaker(
            dx=voxel_size,
            n=nxy,
            nz=nz,
            parameterization=parameterization,
            progressbars=progressbars,
        )
    raise ValueError(
        f"Unknown ice_model '{ice_model}'. Choose 'gd', 'random', or 'none'."
    )


class DisplacedSolvent:
    """
    The mean potential of the solvent a dry specimen displaces.

    A specimen in ice is imaged through its potential less that of the
    water it displaces, and the dose envelope is measured on that contrast
    (Grant & Grigorieff [1]_), so the envelope has to reach both. Damaging
    the potential alone leaves the displaced water at its full depth, and
    where the two nearly cancel the contrast fades several times faster
    than the envelope. This is the field to take out of the specimen before
    it is damaged and to put back after: ``occupancy * mean * window``, with
    ``mean`` the potential of the unweighted ice and ``window`` its profile.
    The ice's own structure is in neither term and is never filtered.

    The occupancy is held at half precision, on the specimen's device.

    Parameters
    ----------
    dry : torch.Tensor
        The undamaged specimen without its ice, ``(B, Z, Y, X)``, in volts.
    voxel_size : float
        In Angstrom.
    solvent_total : float
        The sum over voxels of the ice the blend added to `dry`, which fixes
        ``mean``: the blend weights the ice by ``1 - occupancy``.
    full_potential : float or torch.Tensor, optional
        The occupancy reference the blend used.
    profile : IceProfile, optional
        The profile the blend confined the ice to.
    device : torch.device or str, optional
        Where the occupancy blur runs. Default `dry`'s own.

    References
    ----------
    .. [1] Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
       single particle cryo-EM using a 2.6 Å reconstruction of rotavirus VP6.
       *eLife*, 4, e06980. https://doi.org/10.7554/eLife.06980
    """

    def __init__(
        self,
        dry: torch.Tensor,
        voxel_size: float,
        solvent_total: float,
        full_potential: float | torch.Tensor = FULL_OCCUPANCY_POTENTIAL_V,
        profile: "IceProfile | None" = None,
        device: torch.device | str | None = None,
    ) -> None:
        nz, ny, nx = dry.shape[-3:]
        self.voxel_size = voxel_size
        self.profile = profile
        self.chunk = max(1, 2**24 // (ny * nx))
        self.occupancy = torch.empty(dry.shape, dtype=torch.float16, device=dry.device)
        free = 0.0
        for z0, z1, occ in potential_occupancy_slabs(
            dry, voxel_size, self.chunk, full_potential=full_potential, device=device
        ):
            room = 1.0 - occ
            window = self._window(z0, z1, occ.device)
            free += float((room if window is None else room * window).sum())
            self.occupancy[..., z0:z1, :, :] = occ.to(dry.device, torch.float16)
            del occ, room
        self.mean = solvent_total / free if free > 0.0 else 0.0

    def _window(self, z0: int, z1: int, device: torch.device) -> torch.Tensor | None:
        if self.profile is None:
            return None
        nz, _, nx = self.occupancy.shape[-3:]
        return self.profile.window(
            nz, nx, self.voxel_size, z_slice=slice(z0, z1), device=device
        )

    def add_(self, V: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
        """Add `sign` times the displaced solvent to `V`, in place."""
        nz = V.shape[-3]
        for z0 in range(0, nz, self.chunk):
            z1 = min(z0 + self.chunk, nz)
            term = self.occupancy[..., z0:z1, :, :].to(V.device, V.dtype)
            window = self._window(z0, z1, V.device)
            if window is not None:
                term = term * window
            V[..., z0:z1, :, :].add_(term, alpha=sign * self.mean)
        return V


def blend_ice_into_volume(
    V: torch.Tensor,
    icemaker: "IceBank | RandomIcemaker",
    voxel_size: float,
    full_potential: float = FULL_OCCUPANCY_POTENTIAL_V,
    relax_steps: int = 0,
    profile: "IceProfile | None" = None,
    inplace: bool = False,
    sigma_angstrom: float = WATER_COARSE_GRAIN_SIGMA_ANGSTROM,
    absorption: AbsorptionTarget | None = None,
    ice_filter: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """
    Add ice into a scattering-potential volume, weighted by how much room
    is left in each voxel.

    Same rule used across specter's ice integration points: a voxel takes
    ice in proportion to the fraction of it not already occupied, per
    :func:`~specter.potential.potential_occupancy`.

    Parameters
    ----------
    V : torch.Tensor
        Scattering-potential volume, shape (B, Z, Y, X).
    icemaker : IceBank or RandomIcemaker
        Ice source. An :class:`IceBank` draws a tiled crop matching ``V``'s
        own size via :meth:`IceBank.generate_big_ice`; a
        :class:`RandomIcemaker` is called via
        :meth:`RandomIcemaker.generate_ice` (its own fixed ``(n, dx, nz)``
        must already match ``V``).
    voxel_size : float
        Voxel size in Å, forwarded to ``IceBank.generate_big_ice``.
    full_potential : float, optional
        Potential of a fully-occupied voxel, V, forwarded to
        :func:`~specter.potential.potential_occupancy`. Default
        :data:`~specter.potential.FULL_OCCUPANCY_POTENTIAL_V`.
    relax_steps : int, optional
        Forwarded to :meth:`IceBank.generate_big_ice` (ignored for
        ``RandomIcemaker``, which has no tile seams to relax). Default 0,
        matching every higher-level caller (``Ice.relax_steps``).
    profile : IceProfile, optional
        Laterally varying thickness. Ice is still generated at ``V``'s full
        ``(nz, nxy, nxy)`` extent and then confined to the profile by
        :meth:`~specter.ice.IceProfile.window`, so the caller is responsible
        for having sized ``V`` deep enough (see
        :meth:`~specter.ice.IceProfile.required_nz`). Default None: ice fills
        the box, as it always has.
    inplace : bool, optional
        Write the result into ``V`` instead of a copy, returning ``V`` itself.
        Saves one whole canvas -- 33.6 GB at ``micrograph_size`` -- but leaves
        the caller no pre-ice volume, so only pass this when nothing else holds
        a reference to ``V`` (``MicrographSpecimenGenerator`` keeps one for
        ``save_clean_exitwaves``). Default False.
    sigma_angstrom : float, optional
        Coarse-graining length in Angstrom for that fallback, forwarded to
        :func:`~specter.potential.potential_occupancy`. Ignored when
        ``occupancy`` is given. Default
        :data:`~specter.potential.WATER_COARSE_GRAIN_SIGMA_ANGSTROM`.
    absorption : AbsorptionTarget, optional
        Also write the mean-free-path absorption field of the specimen and
        the ice into ``absorption.out``, from the occupancy of ``V`` as it was
        before any ice was added: the same read that weights the ice, so the
        two agree voxel for voxel and the volume is not blurred twice. Default
        None.
    ice_filter : callable, optional
        Applied in place to the whole unweighted ice canvas ``(B, Z, Y, X)``
        before it is confined to `profile` and weighted by occupancy: the
        solvent-exposure filter (:func:`~specter.ice.apply_solvent_exposure`),
        which acts on the ice's own structure, not on the hole the specimen
        cuts into it. Default None.

    Returns
    -------
    torch.Tensor
        ``V`` with ice added at masked voxels; same shape/dtype/device.
        ``V`` itself when ``inplace``, a new tensor otherwise.

    Raises
    ------
    ValueError
        If ``V`` is not square in XY and an `IceProfile` is given, which is
        built for a square field, or if a `RandomIcemaker` was built for a
        grid other than ``V``'s.
    """
    batchsize, nz, ny, nxy = V.shape
    if ny != nxy and profile is not None:
        raise ValueError(
            f"a {ny} x {nxy} (Y, X) volume takes ice that fills its box; an "
            "IceProfile needs a square one"
        )
    if isinstance(icemaker, RandomIcemaker) and (
        icemaker.nz,
        icemaker.ny,
        icemaker.n,
    ) != (nz, ny, nxy):
        raise ValueError(
            f"the RandomIcemaker was built for a {icemaker.nz} x {icemaker.ny} x "
            f"{icemaker.n} (Z, Y, X) grid, and the volume is {nz} x {ny} x {nxy}"
        )
    if (
        isinstance(icemaker, IceBank)
        and V.device.type == "cpu"
        and icemaker.device.type != "cpu"
    ):
        # The volume is on the host because it does not fit the device (a
        # micrograph canvas), and the bank has a device. Building the ice
        # where V lives would put tile placement, the splat, the kernel
        # convolution and the occupancy blur all on the CPU over a canvas
        # of tens of GB: 11 of the 13 minutes of a 2048-pixel micrograph,
        # and a second host canvas for the ice. Instead the molecules are
        # drawn once and every voxel step runs on the device a z-slab at a
        # time, adding each finished slab into V. Same result to float
        # noise; peak device memory is a few slabs, host memory is V.
        out = V if inplace else V.clone()
        for b in range(batchsize):
            _blend_ice_slabwise(
                out[b : b + 1],
                icemaker,
                voxel_size,
                full_potential=full_potential,
                relax_steps=relax_steps,
                profile=profile,
                sigma_angstrom=sigma_angstrom,
                absorption=(
                    None
                    if absorption is None
                    else AbsorptionTarget(
                        absorption.out[b : b + 1],
                        absorption.specimen,
                        absorption.solvent,
                    )
                ),
                ice_filter=ice_filter,
            )
        return out
    if isinstance(icemaker, IceBank):
        # Built on V's OWN device, not the icemaker's. The ice volume is the
        # same shape as V, so at micrograph scale it is gigabytes -- a
        # 500 x 4096 x 4096 canvas is 33.5 GB -- and generating it on the
        # icemaker's device only to copy it to V's needs both at once. When a
        # caller has deliberately assembled V off the GPU because it does not
        # fit there (`MicrographSpecimenGenerator`'s `move_to_cpu`), building
        # the ice on the GPU anyway defeats that and OOMs.
        ice = icemaker.generate_big_ice(
            n=(ny, nxy),
            dx=voxel_size,
            nz=nz,
            batchsize=batchsize,
            relax_steps=relax_steps,
            device=V.device,
        )
    else:
        ice = icemaker.generate_ice(batchsize=batchsize).to(V.device)
    if ice_filter is not None:
        ice_filter(ice)
    if profile is not None:
        # Chunked in z so the (nz, nxy, nxy) window never exists in full
        # alongside the ice volume it multiplies -- at micrograph_size both are
        # gigabytes. The chunk holds ~64 MB of float32.
        chunk = max(1, 2**24 // (ny * nxy))
        for start in range(0, nz, chunk):
            sl = slice(start, min(start + chunk, nz))
            ice[:, sl] *= profile.window(
                nz, nxy, voxel_size, z_slice=sl, device=ice.device
            )[None]
    # Blended a z-slab at a time, in place into `ice`, then accumulated into
    # `V`. The obvious spelling, `V + ice * (1 - potential_occupancy(V))`, holds
    # FIVE tensors the size of the whole canvas at once -- V, ice, the
    # weight, the product, and the sum -- which at
    # micrograph_size is 5 x 33.6 GB and is most of why a 4096-pixel micrograph
    # peaked at 237 GB of RSS. Slabbing bounds the mask and the product to one
    # slab each, and the two accumulations are in-place, so the peak is V plus
    # ice plus a slab.
    #
    # No global reduction: the occupancy weight is per-voxel and absolute,
    # so a slab needs nothing but itself. (A rule relative to `V.max()`
    # would make the whole volume's contents an input to every voxel's ice.)
    out = V if inplace else V.clone()
    chunk = max(1, 2**24 // (ny * nxy))
    blender = IceSlabBlender(
        voxel_size, full_potential=full_potential, sigma_angstrom=sigma_angstrom
    )
    for start in range(0, nz, chunk):
        end = min(start + chunk, nz)
        window = (
            profile.window(
                nz, nxy, voxel_size, z_slice=slice(start, end), device=ice.device
            )[None]
            if absorption is not None and profile is not None
            else None
        )
        blender.add(
            out, ice[:, start:end], start, end, absorption=absorption, window=window
        )
    return out


def _slab_bucket_reads(
    n_buckets: int, chunk: int, nz: int, lo: int, hi: int
) -> list[tuple[int, int, int]]:
    """
    The bucket ranges a slab reads, one per wrap of the canvas that reaches it.

    Parameters
    ----------
    n_buckets, chunk, nz
        As for :func:`_slab_atoms`.
    lo, hi : int
        The slab's voxel z range, halo included.

    Returns
    -------
    list of tuple of int
        ``(shift, b0, b1)``: the molecules with ``z + shift`` in
        ``[lo - 1, hi + 1)`` (voxels) lie in buckets ``[b0, b1)``. In the
        order the slab's molecules are concatenated.
    """
    out = []
    for shift in (0, nz, -nz):
        # Molecules with z + shift in [lo - 1, hi + 1) have z in
        # [lo - 1 - shift, hi + 1 - shift); the buckets covering that.
        b0 = max(0, math.floor((lo - 1 - shift) / chunk))
        b1 = min(n_buckets, math.ceil((hi + 1 - shift) / chunk))
        if b1 > b0:
            out.append((shift, b0, b1))
    return out


def _slab_atoms(
    fetch: Callable[[int, int], torch.Tensor],
    n_buckets: int,
    chunk: int,
    nz: int,
    dx: float,
    lo: int,
    hi: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Molecules whose voxel z lies in ``[lo - 1, hi + 1)``, in slab-local coordinates.

    The canvas ends are wrapped, since the whole-canvas convolution is
    periodic in z. The splat maps ``coord / dx + depth // 2`` to the voxel
    index, which must come out as ``zv - lo``.

    Parameters
    ----------
    fetch : callable
        ``fetch(b0, b1)`` returns the molecules of z buckets ``[b0, b1)`` in
        Å, shape ``(M, 3)``, on `device`, in canvas order.
    n_buckets : int
        Number of z buckets.
    chunk : int
        Voxels of z per bucket.
    nz : int
        Canvas depth in voxels.
    dx : float
        Voxel size in Å.
    lo, hi : int
        The slab's voxel z range, halo included.
    device : torch.device or str
        Device of the returned coordinates.
    dtype : torch.dtype, optional
        Dtype of an empty result. Default float32.

    Returns
    -------
    torch.Tensor
        Shape ``(M, 3)`` on `device`, with the dtype `fetch` returns. ``M``
        is zero when no molecule falls in the slab, which a thin or sparsely
        drawn canvas can produce.
    """
    depth = hi - lo
    parts = []
    for shift, b0, b1 in _slab_bucket_reads(n_buckets, chunk, nz, lo, hi):
        xyz = fetch(b0, b1)
        z = xyz[:, 2] / dx + nz // 2 + shift
        m = (z >= lo - 1) & (z < hi + 1)
        if not bool(m.any()):
            continue
        z_local = (z[m] - lo - depth // 2) * dx
        parts.append(torch.cat([xyz[m, :2], z_local[:, None]], dim=1))
        del xyz, z, m
    if not parts:
        return torch.zeros((0, 3), device=device, dtype=dtype)
    return torch.cat(parts, dim=0)


def _blend_ice_slabwise(
    V: torch.Tensor,
    bank: IceBank,
    voxel_size: float,
    full_potential: float = FULL_OCCUPANCY_POTENTIAL_V,
    relax_steps: int = 0,
    profile: "IceProfile | None" = None,
    sigma_angstrom: float = WATER_COARSE_GRAIN_SIGMA_ANGSTROM,
    slab_voxels: int = 2**27,
    absorption: AbsorptionTarget | None = None,
    ice_filter: Callable[[torch.Tensor], None] | None = None,
    slab_molecules: int = 2**26,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    :func:`blend_ice_into_volume` for one host-resident volume, slab by slab
    on the bank's device.

    Each slab of ice (:class:`_IceSlabs`) is weighted by the occupancy of
    the pristine potential and added into V. The occupancy blur reads a halo
    of the volume beyond the slab (:class:`IceSlabBlender`), where the ice
    already added to the previous slab is subtracted back before the blur
    reads it, as the whole-canvas path does.

    Parameters
    ----------
    V : torch.Tensor
        Shape ``(1, nz, ny, n)``, on the host; modified in place.
    bank : IceBank
        On the compute device.
    voxel_size : float
        Voxel size in Å.
    full_potential, relax_steps, profile, sigma_angstrom
        As for :func:`blend_ice_into_volume`.
    slab_voxels : int, optional
        Voxels per slab core; the working canvases are a few times this.
        Default ``2**27`` (0.5 GB of float32).
    slab_molecules : int, optional
        Molecules per slab core, the other bound on a slab: its coordinates
        are moved to the device whole. Counted at the library's mean
        density. Default ``2**26`` (0.8 GB).
    generator : torch.Generator, optional
        Source of the tiles' draws. Default is the global RNG.
    absorption, ice_filter
        As for :func:`blend_ice_into_volume`. A filter needs the whole ice
        canvas at once, which this path otherwise never holds: the ice slabs
        are then built into a host canvas the size of `V`, filtered there,
        and blended from it slab by slab. That second host canvas, and the
        filter's own transient spectrum, are the cost of the filter.

    Returns
    -------
    torch.Tensor
        `V`.
    """
    assert V.shape[0] == 1
    _, nz, ny, n = V.shape
    dx = voxel_size
    blender = IceSlabBlender(
        dx, full_potential=full_potential, sigma_angstrom=sigma_angstrom
    )
    slabs = _IceSlabs(
        bank,
        (nz, ny, n),
        dx,
        relax_steps=relax_steps,
        slab_voxels=slab_voxels,
        slab_molecules=slab_molecules,
        generator=generator,
    )
    device = slabs.device

    unweighted: Iterable[tuple[int, int, torch.Tensor]] = slabs
    if ice_filter is not None:
        ice_canvas = torch.empty_like(V)
        for z0, z1, ice in slabs:
            ice_canvas[:, z0:z1] = ice.to(V.device)
        ice_filter(ice_canvas)
        unweighted = (
            (z0, z1, ice_canvas[:, z0:z1].to(device, copy=True))
            for z0, z1 in (
                (z0, min(z0 + slabs.chunk, nz)) for z0 in range(0, nz, slabs.chunk)
            )
        )

    for z0, z1, ice in unweighted:
        window = None
        if profile is not None:
            window = profile.window(nz, n, dx, z_slice=slice(z0, z1), device=device)[
                None
            ]
            ice *= window

        blender.add(V, ice, z0, z1, absorption=absorption, window=window)
        del ice, window
    return V


class _IceSlabs:
    """
    The unweighted ice of a canvas, built a z-slab at a time on the bank's
    device, in ascending z.

    Each slab's molecules (those within a halo of it, with the canvas ends
    wrapped so the convolution is periodic in z as in
    :meth:`IceBank.generate_big_ice`) are splatted onto a slab canvas and
    convolved with the water kernel (circular in xy, real context in z). The
    tiles are drawn when this is made, from `generator`; iterating it once
    yields ``(z0, z1, ice)`` for ``z0`` in ``range(0, nz, chunk)``, with
    ``ice`` of shape ``(1, z1 - z0, ny, n)``.

    Parameters
    ----------
    bank : IceBank
        On the compute device.
    shape : tuple of int
        The canvas, ``(nz, ny, n)``.
    voxel_size : float
        Voxel size in Å.
    relax_steps : int, optional
        As for :func:`blend_ice_into_volume`. Default 0.
    slab_voxels, slab_molecules, generator
        As for :func:`_blend_ice_slabwise`.
    """

    def __init__(
        self,
        bank: IceBank,
        shape: tuple[int, int, int],
        voxel_size: float,
        relax_steps: int = 0,
        slab_voxels: int = 2**27,
        slab_molecules: int = 2**26,
        generator: torch.Generator | None = None,
    ) -> None:
        nz, ny, n = shape
        device = bank.device
        dx = voxel_size
        self.shape, self.dx, self.device = (nz, ny, n), dx, device
        self.kernel = bank._get_kernel(dx).to(device)
        kr = self.kernel.shape[0] // 2
        # The ice of the core depends on the splatted molecules within the
        # kernel's reach of it, and nothing further: the occupancy blur's
        # wider halo reads the volume, not the ice, so it need not be
        # splatted and convolved (at 1 A it was 7 slices a side for an
        # 8-slice core, against 4). Two slices beyond the reach, not one: the
        # splat is periodic, and the molecules a voxel past either face of
        # the slab wrap into its first two and last slices.
        halo = kr + 2

        # A slab is bounded by its molecules as well as its voxels: a voxel
        # holds 0.03 waters at 1 A but 4 at 5 A, where a 6000 x 6000 x 1500 A
        # tomogram's 1.8e9 molecules put 7 GB of coordinates in a slab of
        # 2**27 voxels. At 1 A the voxel bound is the smaller. The count is
        # the library's mean density over the canvas, known before any is
        # drawn.
        per_slice = max(1.0, bank._number_density() * ny * n * dx**3)
        chunk = max(
            1, min(slab_voxels // (ny * n), nz, int(slab_molecules / per_slice))
        )
        n_buckets = -(-nz // chunk)
        self.kr, self.halo, self.chunk, self.n_buckets = kr, halo, chunk, n_buckets

        self._layers: _TileLayers | None = None
        if relax_steps > 0:
            # Relaxing the seams moves molecules against their neighbours
            # across the whole canvas, so the canvas is drawn whole: every
            # molecule, bucketed by slab and parked on the host. Bucketing is
            # a radix sort on small integer keys (3 s for 3e8 on the host,
            # against 37 s for a full sort of the z values), and the exact z
            # window is applied on the device per slab.
            pos = bank.big_ice_positions(
                (ny, n),
                dx,
                nz,
                relax_steps=relax_steps,
                device=device,
                generator=generator,
                to_host=True,
            )
            zv = pos[:, 2] / dx + nz // 2  # voxel z index, as the splat computes it
            key = (zv / chunk).floor().clamp_(0, n_buckets - 1).to(torch.int16).numpy()
            order = torch.from_numpy(np.argsort(key, kind="stable"))
            self._pos = pos.index_select(0, order)
            del zv, order, pos
            self._offsets = np.concatenate(
                [[0], np.cumsum(np.bincount(key, minlength=n_buckets))]
            )
            del key
        else:
            # Unrelaxed, the canvas is drawn a layer of tiles at a time as
            # the slabs reach it: the same molecules, served in the same
            # order, but the host holds a few layers instead of all 1.8e9
            # molecules of a 6000 x 6000 x 1500 A tomogram (88 -> ~15 GB of
            # RSS).
            self._layers = _TileLayers(
                bank, (ny, n), dx, nz, chunk, generator=generator
            )
            self._layers.plan(
                [
                    [
                        (b0, b1)
                        for _, b0, b1 in _slab_bucket_reads(
                            n_buckets, chunk, nz, z0 - halo, min(z0 + chunk, nz) + halo
                        )
                    ]
                    for z0 in range(0, nz, chunk)
                ]
            )

    def _fetch(self, b0: int, b1: int) -> torch.Tensor:
        if self._layers is not None:
            return self._layers.fetch(b0, b1, self.device)
        return self._pos[self._offsets[b0] : self._offsets[b1]].to(self.device)

    def __iter__(self) -> Iterator[tuple[int, int, torch.Tensor]]:
        nz = self.shape[0]
        for slab_index, z0 in enumerate(range(0, nz, self.chunk)):
            z1 = min(z0 + self.chunk, nz)
            # Not bound to a name here, so the caller's last reference frees
            # the slab while this generator waits for the next.
            yield z0, z1, self._slab(slab_index, z0, z1)

    def _slab(self, slab_index: int, z0: int, z1: int) -> torch.Tensor:
        """The ice of slices ``[z0, z1)``, ``(1, z1 - z0, ny, n)``."""
        nz, ny, n = self.shape
        dx, kr, halo, device = self.dx, self.kr, self.halo, self.device
        lo, hi = z0 - halo, z1 + halo
        depth = hi - lo
        coords = _slab_atoms(
            self._fetch, self.n_buckets, self.chunk, nz, dx, lo, hi, device
        )
        if self._layers is not None:
            self._layers.release(slab_index)
        # Only the molecules that reach the rows convolved below (a molecule
        # splats into its floor row and the next), with half a voxel to spare
        # each way against rounding: the rest of the halo's would be splatted
        # into rows that are dropped. None of them wraps, and every row kept
        # receives the same molecules in the same order.
        zv = coords[:, 2] / dx + depth // 2
        coords = coords[(zv >= halo - kr - 1.5) & (zv < halo + (z1 - z0) + kr + 0.5)]
        del zv
        deltas = torch.zeros(depth, ny, n, device=device)
        # In atom chunks: the splat's per-corner index set is ~30 bytes per
        # molecule, and a 4096-pixel slab holds tens of millions of them.
        for a0 in range(0, len(coords), _SLAB_SPLAT_ATOMS):
            soft_voxelize_coordinates_into(
                deltas, coords[a0 : a0 + _SLAB_SPLAT_ATOMS], dx, periodic=True
            )
        del coords
        # Convolved over the core and the kernel's reach of it only: the
        # rest of the halo is there for the splat (see `halo`), and its own
        # convolution would be discarded.
        reach = deltas[halo - kr : halo + (z1 - z0) + kr]
        padded = F.pad(reach[None, None], (kr, kr, kr, kr, 0, 0), mode="circular")[:, 0]
        del deltas, reach
        convolved = spatial_convolve3d_same(padded, self.kernel)
        del padded
        # The core alone, copied out so that the margins are not held while
        # the slab is blended.
        return convolved[:, kr : kr + (z1 - z0), kr:-kr, kr:-kr].clone()
