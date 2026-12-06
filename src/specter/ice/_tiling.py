"""
`_IceTiling`: the half of `IceBank` that serves a request larger than any
cached config, by tiling independently drawn crops, relaxing the seams
between them with a short local MLBOP step, and trimming to the request.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch


from ..arrays import (
    soft_voxelize_coordinates_into,
)
from ..cpu_threads import limited_cpu_threads
from ..progress import track
from ._energy import LDA_ENERGY_PER_ATOM_EV, MLBOP
from ._helpers import GridSize, grid_yx
from ._kernels import ice_potential_from_deltas

if TYPE_CHECKING:
    pass


#: Molecules splatted per call when a canvas is built a slab at a time (here
#: and in `_blend_ice_slabwise`). Bounds the splat's transient index set and
#: the sort behind its deterministic accumulation: 0.75 GB at 2**20, where
#: 2**22 held 3 GB beside a 1.7 GB canvas (a 1250 A column at 512 px). The
#: canvas is the same bit for bit at either size (``index_put_`` accumulates
#: in index order across calls as within one), and no slower.
_SLAB_SPLAT_ATOMS = 2**20


class _IceTiling:
    """
    Tiling, seam relaxation and the big-canvas entry points of `IceBank`.

    A mixin: every attribute it reads is set by `IceBank`, which is the only
    class that uses it. The methods are grouped here because they never touch
    a single crop's extraction, only how crops are assembled.
    """

    _configs: list[dict]
    progressbars: bool
    device: torch.device
    positions: torch.Tensor | None
    current_icedeltas: torch.Tensor | None
    n: int | None
    dx: float | None
    nz: int | None
    box_x: float | None
    box_y: float | None
    box_z: float | None

    def _extract_crop(
        self,
        crop_extent: tuple[float, float, float],
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError  # IceBank

    def _get_kernel(self, dx: float) -> torch.Tensor:
        raise NotImplementedError  # IceBank

    def _draw_crop(
        self,
        crop_extent: tuple[float, float, float],
        generator: torch.Generator | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        raise NotImplementedError  # IceBank

    def _number_density(self) -> float:
        raise NotImplementedError  # IceBank

    def _crop_from_draw(
        self,
        crop_extent: tuple[float, float, float],
        draw: tuple[dict, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        raise NotImplementedError  # IceBank

    def _iter_tiles(
        self,
        tile_grid_shape: tuple[int, int, int],
        tile_extent: float,
        seam_margin: float,
        halo_margin: float,
        generator: torch.Generator | None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Draw the tiles of a grid one at a time.

        Yields
        ------
        positions : torch.Tensor
            One tile's molecules in the assembled frame, ``(N, 3)`` Å, on the
            bank's device.
        mobile, halo : torch.Tensor
            Bool masks over those molecules, see :meth:`_place_tiles`.
        """
        nx, ny, nz_tiles = tile_grid_shape
        half = tile_extent / 2
        tile_indices = [
            (ix, iy, iz)
            for ix in range(nx)
            for iy in range(ny)
            for iz in range(nz_tiles)
        ]
        # A tile is a few hundred small ops (offsets, masks, the crop's own
        # bookkeeping) around one real gather; on a many-core host the small
        # ops dominated at the default thread pool -- see cpu_threads.
        with limited_cpu_threads():
            for ix, iy, iz in track(
                tile_indices,
                description="Placing ice tiles",
                disable=not self.progressbars or len(tile_indices) == 1,
                transient=True,
            ):
                crop = self._extract_crop(
                    (tile_extent, tile_extent, tile_extent), generator=generator
                )
                offset = torch.tensor(
                    [
                        (ix - (nx - 1) / 2) * tile_extent,
                        (iy - (ny - 1) / 2) * tile_extent,
                        (iz - (nz_tiles - 1) / 2) * tile_extent,
                    ],
                    device=crop.device,
                    dtype=crop.dtype,
                )
                dist_to_face = crop.abs()
                mobile = (dist_to_face > (half - seam_margin)).any(dim=1)
                halo = (dist_to_face > (half - seam_margin - halo_margin)).any(dim=1)
                yield crop + offset, mobile, halo

    def _place_tiles(
        self,
        tile_grid_shape: tuple[int, int, int],
        tile_extent: float,
        seam_margin: float,
        generator: torch.Generator | None = None,
        halo_margin: float = 0.0,
        to_host: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float, float]]:
        """
        Draw one independently rotated/translated crop of size
        ``tile_extent`` per grid cell and place them side by side.

        Parameters
        ----------
        tile_grid_shape : tuple of int
            Number of tiles ``(nx, ny, nz)`` along each axis.
        tile_extent : float
            Edge length of each cubic tile, in Å.
        seam_margin : float
            Distance (Å) from a tile's own face within which its atoms are
            flagged mobile (see ``mobile_mask`` below).
        generator : torch.Generator, optional
            Source of every tile's random rotation and translation, passed to
            ``_extract_crop``. Default is the global RNG.
        halo_margin : float, optional
            Extra distance (Å) beyond ``seam_margin``, used to additionally
            flag frozen atoms close enough to a face that a mobile atom
            (from this tile or a neighbor sharing that face) could still be
            within interaction range of them -- see ``halo_mask`` below.
            Default 0.0 (``halo_mask`` then equals ``mobile_mask``).
        to_host : bool, optional
            Move each tile's atoms to the host as they are drawn, so the
            device never holds the whole assembled set (3 GB at a
            4096-pixel micrograph, plus as much again for the final
            concatenation). Default False.

        Returns
        -------
        positions : torch.Tensor
            All placed atoms, shape (N, 3), centered at the origin.
        mobile_mask : torch.Tensor
            Bool mask, True for atoms within ``seam_margin`` of their own
            tile's own face (candidates for seam relaxation).
        halo_mask : torch.Tensor
            Bool mask, True for atoms within ``seam_margin + halo_margin``
            of their own tile's own face -- a superset of ``mobile_mask``
            wide enough to cover every frozen atom that could still
            interact with some mobile atom, given the energy model's finite
            interaction range. Two tiles placed side by side share the same
            physical face location, so this per-tile, own-face-only test
            already covers atoms relevant to a neighboring tile's mobile
            atoms too, without needing an explicit cross-tile neighbor
            search. Used by ``_relax_seams`` to avoid feeding the entire
            assembled volume into the energy model on every step.
        assembled_box : tuple of float
            The full tiled box size, ``(nx*tile_extent, ny*tile_extent,
            nz*tile_extent)`` -- generally larger than the final requested
            extent; the caller trims down afterward.
        """
        nx, ny, nz_tiles = tile_grid_shape
        parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for pos, mobile, halo in self._iter_tiles(
            tile_grid_shape, tile_extent, seam_margin, halo_margin, generator
        ):
            if to_host:
                pos, mobile, halo = pos.cpu(), mobile.cpu(), halo.cpu()
            parts.append((pos, mobile, halo))
        positions = torch.cat([p for p, _, _ in parts], dim=0)
        mobile_mask = torch.cat([m for _, m, _ in parts], dim=0)
        halo_mask = torch.cat([h for _, _, h in parts], dim=0)
        assembled_box = (nx * tile_extent, ny * tile_extent, nz_tiles * tile_extent)
        return positions, mobile_mask, halo_mask, assembled_box

    def _relax_seams(
        self,
        positions: torch.Tensor,
        mobile_mask: torch.Tensor,
        halo_mask: torch.Tensor,
        box: tuple[float, float, float],
        n_steps: int,
        lr: float,
        mlbop_target: float | None,
        device: torch.device | str,
    ) -> torch.Tensor:
        """
        Short local MLBOP-only relaxation of atoms near tile seams, holding
        every other atom fixed. Naive tiling alone leaves E/atom flipped
        from favorable to unfavorable at the seams; this recovers most of it
        within a few seconds.

        Only ``halo_mask`` atoms (mobile atoms plus the surrounding frozen
        band from ``_place_tiles``) are ever fed into the energy model.
        ML-BOP's own cutoff is ~3.55 A (``MLBOP.r_cut``), and the three-body
        term reaches one further hop, so anything outside that band cannot
        influence a mobile atom's energy or gradient -- including it would
        only add cost (this model's per-step cost scales with however many
        atoms are passed in, not just how many need a gradient), not
        accuracy. For a many-tile assembly the excluded bulk can be the
        overwhelming majority of atoms, so this matters a lot in practice.
        The untouched bulk (``~halo_mask``) is reattached unchanged at the
        end without ever being moved to ``device``, and the result is
        returned on the device `positions` came on: the host under
        ``to_host``, the bank's device otherwise.

        Explicitly wrapped in ``torch.enable_grad()`` since this is called
        from ``generate_big_ice``/``generate_big_ice_deltas``, which callers
        commonly wrap in ``torch.no_grad()`` (matching how downstream
        imaging pipelines run ice generation under inference mode) --
        without this, ``requires_grad_(True)`` on a leaf tensor is silently
        overridden by the ambient no-grad context and ``loss.backward()``
        raises (no ``grad_fn`` was ever built).
        """
        if not mobile_mask.any():
            return positions
        far_mask = ~halo_mask
        local_frozen_mask = halo_mask & ~mobile_mask
        with torch.enable_grad():
            model = MLBOP(device=device)
            frozen = positions[local_frozen_mask].to(device)
            mobile = positions[mobile_mask].to(device).clone().requires_grad_(True)
            opt = torch.optim.Adam([mobile], lr=lr)
            for _ in track(
                range(n_steps),
                description="Relaxing tile seams",
                disable=not self.progressbars,
                transient=True,
            ):
                opt.zero_grad()
                full = torch.cat([frozen, mobile], dim=0)
                result = model.compute_energy(full, box_size=box, pbc=True)
                loss = (
                    result["E_per_atom"]
                    if mlbop_target is None
                    else (result["E_per_atom"] - mlbop_target) ** 2
                )
                loss.backward()
                opt.step()
        home = positions.device
        return torch.cat(
            [positions[far_mask], frozen.to(home), mobile.detach().to(home)], dim=0
        )

    def _tile_grid(
        self,
        n: GridSize,
        dx: float,
        nz: int | None,
        tile_extent: float | None,
    ) -> tuple[float, tuple[int, int, int], tuple[float, float, float]]:
        """
        Set the requested box on ``self`` and size the tile grid covering it.

        Parameters
        ----------
        n, dx, nz
            As for :meth:`generate_big_ice_deltas`.
        tile_extent : float or None
            Tile side in Å; None means the smallest cached config's box.

        Returns
        -------
        tile_extent : float
        grid : tuple of int
            Tiles along x, y and z.
        box : tuple of float
            The requested box in Å, ``(x, y, z)``.
        """
        ny, nx = grid_yx(n)
        nz = nz if nz is not None else nx
        self.n, self.dx, self.nz = nx, dx, nz
        box = (nx * dx, ny * dx, nz * dx)
        self.box_x, self.box_y, self.box_z = box
        if tile_extent is None:
            tile_extent = min(c["box_L"] for c in self._configs)
        grid = (
            max(1, math.ceil(box[0] / tile_extent)),
            max(1, math.ceil(box[1] / tile_extent)),
            max(1, math.ceil(box[2] / tile_extent)),
        )
        return tile_extent, grid, box

    def big_ice_positions(
        self,
        n: GridSize,
        dx: float,
        nz: int | None = None,
        tile_extent: float | None = None,
        seam_margin: float = 6.0,
        relax_steps: int = 0,
        relax_lr: float = 0.01,
        mlbop_target: float | None = LDA_ENERGY_PER_ATOM_EV,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
        to_host: bool = False,
    ) -> torch.Tensor:
        """
        The molecules of a tiled canvas, without voxelising them.

        The same draws, tiling, seam relaxation and trimming as
        :meth:`generate_big_ice_deltas`, returning the coordinates instead
        of a canvas. What :func:`blend_ice_into_volume` builds its ice from
        a z-slab at a time when the volume lives on the host: the positions
        of a micrograph-sized canvas are under a gigabyte, the canvas itself
        tens.

        Parameters
        ----------
        n, dx, nz, tile_extent, seam_margin, relax_steps, relax_lr, mlbop_target, device, generator
            As for :meth:`generate_big_ice_deltas`.
        to_host : bool, optional
            Collect the tiles on the host as they are drawn and return the
            result there, so the device never holds the whole set; see
            :meth:`_place_tiles`. Default False.

        Returns
        -------
        torch.Tensor
            Shape ``(N, 3)``, x/y/z in Å centred on the canvas, on `device`
            (the bank's own device by default), or on the host with
            `to_host`.
        """
        if device is None:
            device = self.device
        tile_extent, grid, box = self._tile_grid(n, dx, nz, tile_extent)
        halo_margin = 2.0 * MLBOP().r_cut if relax_steps > 0 else 0.0
        positions, mobile_mask, halo_mask, assembled_box = self._place_tiles(
            grid,
            tile_extent,
            seam_margin,
            generator=generator,
            halo_margin=halo_margin,
            to_host=to_host,
        )
        if relax_steps > 0 and mobile_mask.any():
            positions = self._relax_seams(
                positions,
                mobile_mask,
                halo_mask,
                assembled_box,
                relax_steps,
                relax_lr,
                mlbop_target,
                device,
            )
        # Trim to the requested box BEFORE anything splats these with
        # periodic=True: that flag is an unconditional `index % grid_shape`,
        # and a tile's footprint routinely overhangs the requested box (every
        # edge tile does, and a single tile larger than the request overhangs
        # on all sides), so without the trim far-outside molecules would wrap
        # back in and inflate the density by up to (tile / box)^3 -- measured
        # 5.6x for a 256 A tile filling a 160 A request. What the wrap is for
        # is the sub-voxel fencepost overflow at the true faces, which the
        # trim leaves in place.
        keep = (
            (positions[:, 0].abs() <= box[0] / 2)
            & (positions[:, 1].abs() <= box[1] / 2)
            & (positions[:, 2].abs() <= box[2] / 2)
        )
        return positions[keep] if to_host else positions[keep].to(device)

    def generate_big_ice_deltas(
        self,
        n: GridSize,
        dx: float,
        nz: int | None = None,
        batchsize: int = 1,
        tile_extent: float | None = None,
        seam_margin: float = 6.0,
        relax_steps: int = 0,
        relax_lr: float = 0.01,
        mlbop_target: float | None = LDA_ENERGY_PER_ATOM_EV,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Build a volume larger than any single cached config by tiling
        multiple independently rotated/translated crops together, then
        healing the tile boundaries with a short local MLBOP relaxation.

        For requests that fit within a single cached config, prefer
        :meth:`generate_ice_deltas` instead -- it's cheaper (no relaxation
        needed) and this method's tiling machinery adds unnecessary
        overhead for that case.

        Parameters
        ----------
        n : int or sequence of int
            Number of voxels along x and y, or ``(ny, nx)`` for a canvas
            that is not square.
        dx : float
            Voxel size in Å.
        nz : int, optional
            Number of voxels along z. Defaults to the number along x.
        batchsize : int, optional
            Number of independent volumes. Each draws a fresh tiling and
            relaxation. Default is 1.
        tile_extent : float, optional
            Size (Å) of each tile before assembly. Defaults to the smallest
            cached config's own box size, so any tile position can draw
            from any library entry. Larger tiles mean fewer seams (cheaper
            relaxation, better quality) but require a large enough cached
            config to support them.
        seam_margin : float, optional
            Distance (Å) from a tile's own face within which an atom is
            treated as a seam candidate for relaxation. Default 6.0
            (validated at 256^3 and 128^3).
        relax_steps : int, optional
            Adam steps for the seam relaxation. Default 0 (skip relaxation
            entirely -- naive tiling only, matching every higher-level
            caller's own default). Set to e.g. 200 (the point at which the
            validated 256^3 test had already plateaued) for production-
            quality seams -- see the validation notes on ``_relax_seams``
            for why unrelaxed seams carry measurably unfavorable energy.
        relax_lr : float, optional
            Adam learning rate for the relaxation. Default 0.01.
        mlbop_target : float or None, optional
            Relaxation target energy (see :meth:`_relax_seams`). Default
            -0.413, the real LDA-80K MD reference value.
        device : torch.device or str, optional
            Device to run the relaxation on. Default is ``self.device``.
        generator : torch.Generator, optional
            For reproducibility, on any device: every random draw is a few
            numbers made where the generator lives. A CPU generator and a
            CUDA one seeded alike draw differently (different engines).
            Default is the global RNG.

        Returns
        -------
        icedeltas : torch.Tensor
            Soft-voxelized ice position volumes, shape (batchsize, nz, ny, nx).
        """
        if device is None:
            device = self.device
        tile_extent, _grid, _box = self._tile_grid(n, dx, nz, tile_extent)
        ny, nx = grid_yx(n)
        nz = nz if nz is not None else nx

        # The whole batch is allocated up front and splatted into item by
        # item: a per-item list stacked at the end would hold the batch twice
        # at the moment of the stack. The molecules of one item are drawn in
        # full first (a tenth of the canvas's bytes) and splatted in chunks,
        # the same two steps the host-volume blend takes.
        batch_vox = torch.zeros(batchsize, nz, ny, nx, device=device)
        for b in track(
            range(batchsize),
            description="Generating tiled ice volumes",
            disable=not self.progressbars or batchsize == 1,
            transient=True,
        ):
            positions = self.big_ice_positions(
                n,
                dx,
                nz,
                tile_extent=tile_extent,
                seam_margin=seam_margin,
                relax_steps=relax_steps,
                relax_lr=relax_lr,
                mlbop_target=mlbop_target,
                device=device,
                generator=generator,
            )
            self.positions = positions
            # periodic=True: see generate_ice_deltas -- the outer-boundary
            # fencepost fix, applied to the keep-trimmed, already-relaxed
            # molecule set, so only genuine sub-voxel overflow wraps.
            for a0 in range(0, len(positions), _SLAB_SPLAT_ATOMS):
                soft_voxelize_coordinates_into(
                    batch_vox[b],
                    positions[a0 : a0 + _SLAB_SPLAT_ATOMS],
                    dx,
                    periodic=True,
                )
        self.current_icedeltas = batch_vox
        return self.current_icedeltas

    def generate_big_ice(
        self,
        n: GridSize,
        dx: float,
        nz: int | None = None,
        batchsize: int = 1,
        tile_extent: float | None = None,
        seam_margin: float = 6.0,
        relax_steps: int = 0,
        relax_lr: float = 0.01,
        mlbop_target: float | None = LDA_ENERGY_PER_ATOM_EV,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Build a volume larger than any single cached config (see
        :meth:`generate_big_ice_deltas`) and convolve with the atomic
        potential kernel.

        Parameters are identical to :meth:`generate_big_ice_deltas`.

        Returns
        -------
        icecubes : torch.Tensor
            Convolved ice potential volumes, shape (batchsize, nz, ny, nx).

        Notes
        -----
        Clears ``self.current_icedeltas`` before returning -- see the comment at
        the release. :meth:`generate_ice` keeps its own, much smaller, deltas.
        """
        if device is None:
            device = self.device
        self.generate_big_ice_deltas(
            n=n,
            dx=dx,
            nz=nz,
            batchsize=batchsize,
            tile_extent=tile_extent,
            seam_margin=seam_margin,
            relax_steps=relax_steps,
            relax_lr=relax_lr,
            mlbop_target=mlbop_target,
            device=device,
            generator=generator,
        )
        assert self.current_icedeltas is not None
        kernel = self._get_kernel(dx)
        deltas = self.current_icedeltas.to(device)
        # Released here, unlike `generate_ice`'s small-volume path, which keeps
        # it for inspection. This method exists for volumes too large to come
        # from a single cached config, so the deltas are the same size as the
        # potential being returned -- 33.6 GB at micrograph_size -- and holding
        # them on the instance afterwards keeps a whole extra canvas alive for
        # an attribute nothing reads once the convolution is done.
        self.current_icedeltas = None
        # "auto": the water kernel is 8^3 at 0.73 A/voxel, where cuDNN's direct
        # conv3d on a 512^3 box is 7x slower than the FFT (215 vs 32 ms); the
        # 3^3 kernel of a >= 2 A tomogram voxel still goes direct, as does any
        # volume too large for the FFT's complex working copies.
        # `out=deltas`: the deltas are consumed here and nothing reads them
        # afterwards, so the potential overwrites them instead of taking a
        # second canvas.
        # Periodic: the canvas is a piece of bulk ice, not a molecule in a
        # box, so a face molecule's kernel wraps rather than being cut off
        # (see ice_potential_from_deltas).
        potential = ice_potential_from_deltas(deltas, kernel.to(device), out=deltas)
        del deltas
        return potential


class _TileLayers:
    """
    The molecules of an unrelaxed tiled canvas, drawn a z-layer of tiles at
    a time and served by z bucket.

    :meth:`_IceTiling.big_ice_positions` holds every molecule of a canvas at
    once: 1.8e9 of them for a 6000 x 6000 x 1500 Å tomogram, 21 GB of
    coordinates, with as much again while the tiles are concatenated and
    trimmed and once more while they are sorted into buckets. A slab of the
    blend needs only the molecules of a few buckets, and a tile's molecules
    lie within its own cube, so only the layers of tiles a slab reaches need
    exist: each is built when a slab first needs it and dropped, or cut down
    to the buckets still to be read, once no later slab needs the rest.

    The canvas is the one :meth:`~_IceTiling.big_ice_positions` draws with
    ``relax_steps=0`` from the same stream. Every tile's random draws are
    made up front, in the order that method makes them, and each tile is
    built from its draws, trimmed and bucketed exactly as there. A bucket
    is served in the order the whole-canvas path sorts it into (stably by
    bucket from tile order), so a slab splats the same molecules in the same
    order and the canvas is the same bit for bit.

    Parameters
    ----------
    bank : IceBank
        The library, on the device the tiles are built on.
    n : int or sequence of int
        Voxels along x and y, or ``(ny, nx)``.
    dx : float
        Voxel size in Å.
    nz : int
        Voxels along z.
    chunk : int
        Voxels of z per bucket.
    generator : torch.Generator, optional
        Source of every tile's draws. Default is the global RNG.
    """

    def __init__(
        self,
        bank: "_IceTiling",
        n: GridSize,
        dx: float,
        nz: int,
        chunk: int,
        generator: torch.Generator | None = None,
    ) -> None:
        tile_extent, grid, box = bank._tile_grid(n, dx, nz, None)
        self.bank = bank
        self.dx, self.nz, self.chunk = dx, nz, chunk
        self.grid, self.tile_extent, self.box = grid, tile_extent, box
        self.n_buckets = -(-nz // chunk)
        extent = (tile_extent, tile_extent, tile_extent)
        # Drawn in _iter_tiles' order (z fastest): the stream is the one the
        # whole-canvas draw reads, whatever order the layers are built in.
        self._draws = [
            bank._draw_crop(extent, generator) for _ in range(math.prod(grid))
        ]
        # Layer iz -> what _build returns.
        self._layers: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
        self._future: list[list[tuple[int, int]]] = []

    def _bucket_of(self, z: float) -> int:
        """The bucket a molecule at height `z` (Å) falls in, clamped."""
        b = math.floor((z / self.dx + self.nz // 2) / self.chunk)
        return min(max(b, 0), self.n_buckets - 1)

    def layer_buckets(self, iz: int) -> tuple[int, int]:
        """
        Buckets layer `iz` can hold molecules in, ``[first, last]``.

        Widened by a voxel each way, so rounding at a tile face cannot put
        a molecule outside it.
        """
        nzt = self.grid[2]
        centre = (iz - (nzt - 1) / 2) * self.tile_extent
        half = self.tile_extent / 2
        return (
            self._bucket_of(centre - half - self.dx),
            self._bucket_of(centre + half + self.dx),
        )

    def layers_for(self, b0: int, b1: int) -> list[int]:
        """Layers holding molecules of buckets ``[b0, b1)``."""
        out = []
        for iz in range(self.grid[2]):
            lo, hi = self.layer_buckets(iz)
            if lo < b1 and hi >= b0:
                out.append(iz)
        return out

    def plan(self, reads: list[list[tuple[int, int]]]) -> None:
        """
        Declare every bucket range the caller will read, slab by slab.

        Parameters
        ----------
        reads : list of list of tuple of int
            For each slab, in order, the ``[b0, b1)`` ranges it reads.
        """
        self._future = [list(r) for r in reads]

    def _build(self, iz: int) -> tuple[torch.Tensor, np.ndarray]:
        """
        Draw layer `iz`'s tiles into one host buffer.

        Returns
        -------
        buffer : torch.Tensor
            ``(M, 3)`` molecules on the host, tile by tile in ``(ix, iy)``
            order, each tile sorted stably by bucket.
        offsets : numpy.ndarray
            ``(tiles, n_buckets + 1)``: where bucket ``b`` of tile ``j``
            starts in `buffer`; ``offsets[j, -1]`` is where the tile ends.
        """
        bank = self.bank
        nx, ny, nzt = self.grid
        L = self.tile_extent
        extent = (L, L, L)
        nb = self.n_buckets
        offsets = np.zeros((nx * ny, nb + 1), dtype=np.int64)
        # One allocation per layer, sized generously from the library's
        # density: pages never written are never resident, and a buffer this
        # large is mapped on its own and returned to the system when freed.
        # A tile per allocation would leave the heap holding every layer's
        # worth of freed fragments (10 GB of RSS that nothing used).
        per_tile = 1.1 * max(
            len(c["positions"]) / c["box_L"] ** 3 for c in bank._configs
        )
        buffer = torch.empty((int(per_tile * L**3) * nx * ny + 1024, 3))
        end = 0
        with limited_cpu_threads():
            for j, (ix, iy) in enumerate(
                (ix, iy) for ix in range(nx) for iy in range(ny)
            ):
                crop = bank._crop_from_draw(
                    extent, self._draws[(ix * ny + iy) * nzt + iz]
                )
                # As _iter_tiles and big_ice_positions place and trim it.
                offset = torch.tensor(
                    [
                        (ix - (nx - 1) / 2) * L,
                        (iy - (ny - 1) / 2) * L,
                        (iz - (nzt - 1) / 2) * L,
                    ],
                    device=crop.device,
                    dtype=crop.dtype,
                )
                pos = crop + offset
                keep = (
                    (pos[:, 0].abs() <= self.box[0] / 2)
                    & (pos[:, 1].abs() <= self.box[1] / 2)
                    & (pos[:, 2].abs() <= self.box[2] / 2)
                )
                pos = pos[keep]
                # The bucket key as _blend_ice_slabwise computes it on the
                # host. Divided by 0-d tensors, not Python scalars: CUDA
                # divides by a scalar as a multiply by its reciprocal, which
                # can round a molecule on a bucket edge the other way.
                one = torch.ones((), dtype=pos.dtype, device=pos.device)
                zv = pos[:, 2] / (one * self.dx) + self.nz // 2
                key = (zv / (one * self.chunk)).floor_().clamp_(0, nb - 1).long()
                key, order = torch.sort(key, stable=True)
                if end + len(pos) > len(buffer):
                    grown = torch.empty((2 * len(buffer) + len(pos), 3))
                    grown[:end] = buffer[:end]
                    buffer = grown
                buffer[end : end + len(pos)] = pos[order].cpu()
                offsets[j, 0] = end
                offsets[j, 1:] = end + np.cumsum(
                    torch.bincount(key, minlength=nb).cpu().numpy()
                )
                end += len(pos)
        return buffer, offsets

    def fetch(self, b0: int, b1: int, device: torch.device | str) -> torch.Tensor:
        """
        The molecules of buckets ``[b0, b1)``, in whole-canvas order.

        Parameters
        ----------
        b0, b1 : int
            Bucket range.
        device : torch.device or str
            Device of the result.

        Returns
        -------
        torch.Tensor
            Shape ``(M, 3)``, Å, on `device`.
        """
        nx, ny, nzt = self.grid
        n_tiles = nx * ny * nzt
        pieces, counts, keys = [], [], []
        for iz in self.layers_for(b0, b1):
            if iz not in self._layers:
                self._layers[iz] = self._build(iz)
            buffer, off = self._layers[iz]
            for j in range(len(off)):
                a, b = int(off[j, b0]), int(off[j, b1])
                if b > a:
                    pieces.append(buffer[a:b])
                    counts.append(np.diff(off[j, b0 : b1 + 1]))
                    t = j * nzt + iz  # the tile's index in _iter_tiles order
                    keys.append(np.arange(b0, b1) * n_tiles + t)
        total = sum(len(p) for p in pieces)
        out = torch.empty((total, 3), dtype=torch.float32, device=device)
        if not total:
            return out
        a = 0
        for p in pieces:
            out[a : a + len(p)].copy_(p)
            a += len(p)
        # Whole-canvas order: by bucket, then by tile, then as drawn.
        key = torch.repeat_interleave(
            torch.from_numpy(np.concatenate(keys)).to(device),
            torch.from_numpy(np.concatenate(counts)).to(device),
        )
        order = torch.sort(key, stable=True).indices
        del key
        return out[order]

    def release(self, slab: int) -> None:
        """
        Drop what no slab after `slab` reads: whole layers, or the buckets
        of a layer outside the range still to be read.
        """
        later = [r for reads in self._future[slab + 1 :] for r in reads]
        for iz in list(self._layers):
            lo, hi = self.layer_buckets(iz)
            need = [(max(b0, lo), min(b1, hi + 1)) for b0, b1 in later]
            need = [(b0, b1) for b0, b1 in need if b1 > b0]
            if not need:
                del self._layers[iz]
                continue
            k0 = min(b0 for b0, _ in need)
            k1 = max(b1 for _, b1 in need)
            buffer, off = self._layers[iz]
            lengths = off[:, k1] - off[:, k0]
            if lengths.sum() == off[-1, -1] - off[0, 0]:
                continue
            # Cut each tile to buckets [k0, k1), into a new buffer so the old
            # one is freed whole.
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            kept = torch.empty((int(lengths.sum()), 3))
            for j in range(len(off)):
                kept[starts[j] : starts[j] + lengths[j]] = buffer[
                    int(off[j, k0]) : int(off[j, k1])
                ]
            off = starts[:, None] + np.clip(
                off - off[:, k0 : k0 + 1], 0, lengths[:, None]
            )
            self._layers[iz] = (kept, off)
