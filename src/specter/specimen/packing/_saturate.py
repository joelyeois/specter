"""
Saturated random sequential addition of exact molecular footprints.

Random sequential addition [1]_ places each copy at a random position and
orientation that is still free. Drawing blindly finds the last free positions
only after billions of misses, so a packer that stops after a run of misses
stops well short of the density the method can reach. This module draws
blindly only while that is efficient, and then searches: it takes one
orientation at a time and tests it at every voxel of the volume.

The search is fast because the occupancy is held as bits, 64 voxels to a word.
A copy fits where none of its voxels is occupied, so shifting the occupancy by
each footprint voxel and combining the shifted copies with OR leaves a zero bit
at every position that is free. A few dozen footprint voxels are combined this
way, and the few positions that survive are tested on the whole footprint.

A volume only fills up, so an orientation that fits nowhere never fits again.
One pass over the orientations therefore ends with a volume into which no
further copy fits in any of them.

References
----------
.. [1] Widom, B. (1966). Random sequential addition of hard spheres to a volume.
   *The Journal of Chemical Physics*, 44(10), 3888–3894.
   https://doi.org/10.1063/1.1726548
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import roma
import torch
import torch.nn.functional as F

from ...random_seed import derive_seed
from ...rotations import (
    build_affine_matrix,
    random_rotation_matrix,
    resample_viewing_directions,
    rotate_volume,
)
from ._shape import _placement_positions, cube_mask

# Most random draws tested at once. The search takes over once a full batch
# places fewer copies than `_DRAW_GAIN` of those already placed.
_MAX_BATCH = {"cuda": 2**21, "cpu": 2**17}
_DRAW_GAIN = 0.01
# Footprint voxels tested before the whole footprint, in stages, and about how
# many the search combines.
_PROBE_STAGES = (4, 16, 64, 512)
_SEARCH_PROBES = 64
# Orientations the search tries. More find no more room: 128 and 256 pack
# equally, and 64 about 1% less.
_SEARCH_ORIENTATIONS = 64
# Of one orientation, at most this many times its even share of the copies is
# placed in one go, so that no patch of the volume fills with parallel copies.
_SEARCH_SHARE = 4
# Voxels gathered at once, and voxels rotated at once.
_GATHER_CHUNK = 8_000_000
_ROTATE_CHUNK = 24_000_000
# Words of the search's result turned into positions at once.
_WORD_CHUNK = 2**20
# Footprint voxels kept over all orientations of a species. Fewer orientations
# are drawn when a fine grid would exceed it.
_MAX_TABLE = 2**27
_MIN_ORIENTATIONS = 32
# Copies resolved against each other at once.
_HEAD = 2048


@dataclass
class _Orientations:
    """One species' footprints, as voxel offsets from its anchor.

    The anchor is the packing voxel that holds the molecule's origin.
    """

    rotations: torch.Tensor  # (n, 3, 3), CPU
    body: torch.Tensor  # (sum of sizes, 3), int32: the voxels a copy fills
    body_start: torch.Tensor  # (n + 1,)
    test: torch.Tensor  # the voxels that must be free: `body` and its clearance
    test_start: torch.Tensor
    fine_hi: torch.Tensor  # (n, 3), last render voxel, from the anchor's first
    origin: int  # render voxel of the origin, likewise


def _orient(
    mask: torch.Tensor,
    gap_voxels: float,
    n_orientations: int,
    pool_factor: int,
    device: torch.device,
    seed: int | None,
    source: torch.Tensor | None,
) -> _Orientations:
    """Rotate one species' footprint into `n_orientations` orientations.

    `mask` is at the render voxel size, and each orientation is pooled to the
    packing grid after it is rotated, so the pooled footprint contains the
    rendered one.
    """
    from scipy import ndimage

    body = cube_mask(mask, math.ceil(gap_voxels))
    half = body.shape[0] // 2
    grown = None
    if gap_voxels > 0:
        distance = ndimage.distance_transform_edt(~body.numpy())
        grown = torch.from_numpy(distance <= gap_voxels + 1e-6)
    filled = int((body if grown is None else grown).sum()) // pool_factor**3
    n = min(n_orientations, max(_MIN_ORIENTATIONS, _MAX_TABLE // max(filled, 1)))

    generator = None if seed is None else torch.Generator().manual_seed(seed)
    if source is None:
        R = random_rotation_matrix(n, generator=generator).reshape(-1, 3, 3)
    else:
        R = roma.unitquat_to_rotmat(
            resample_viewing_directions(source, n, generator=generator)
        )
    volume = body.to(device, torch.float32)
    grown_volume = None if grown is None else grown.to(device, torch.float32)

    def turn(v: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return rotate_volume(v, theta, padding_mode="zeros") > 0.5

    def pool(v: torch.Tensor) -> torch.Tensor:
        if pool_factor == 1:
            return v
        p = F.max_pool3d(v[:, None].float(), pool_factor, pool_factor, ceil_mode=True)
        return p[:, 0] > 0

    anchor = half // pool_factor
    xyz: dict[str, list[torch.Tensor]] = {"body": [], "test": []}
    size: dict[str, list[torch.Tensor]] = {"body": [], "test": []}
    fine_hi = []
    for r in R.split(max(1, _ROTATE_CHUNK // volume.numel())):
        theta = build_affine_matrix(r.to(device))
        fine = turn(volume, theta)
        ax = torch.arange(fine.shape[1], device=device)
        # Along each axis, the last voxel any of the other two axes fills.
        zy, zx = fine.any(dim=3), fine.any(dim=2)
        lines = (zy.any(dim=2), zy.any(dim=1), zx.any(dim=1))
        last = [torch.where(line, ax, 0).amax(1) for line in lines]
        fine_hi.append(torch.stack(last, 1) - anchor * pool_factor)
        coarse = pool(fine)
        clear = coarse
        if grown_volume is not None:
            clear = pool(turn(grown_volume, theta)) | coarse
        for name, g in (("body", coarse), ("test", clear)):
            at = torch.nonzero(g)
            xyz[name].append((at[:, 1:] - anchor).to(torch.int32))
            size[name].append(torch.bincount(at[:, 0], minlength=len(r)))

    def starts(sizes: list[torch.Tensor]) -> torch.Tensor:
        s = torch.cat(sizes)
        return torch.cat([s.new_zeros(1), s.cumsum(0)])

    return _Orientations(
        rotations=R,
        body=torch.cat(xyz["body"]),
        body_start=starts(size["body"]),
        test=torch.cat(xyz["test"]),
        test_start=starts(size["test"]),
        fine_hi=torch.cat(fine_hi),
        origin=half - anchor * pool_factor,
    )


def _expand(
    start: torch.Tensor, which: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices of the segments `which` laid end to end, and each one's owner."""
    size = start[which + 1] - start[which]
    owner = torch.repeat_interleave(torch.arange(len(which), device=which.device), size)
    offset = start[which] - (size.cumsum(0) - size)
    return torch.arange(len(owner), device=which.device) + offset[owner], owner


class _BitGrid:
    """The occupancy as bits, 64 voxels of a row to a word, padded by `reach`.

    The padding is free on an axis a copy may cross and occupied on the others,
    so a wall needs no test of its own.
    """

    def __init__(
        self,
        occupancy: torch.Tensor | None,
        shape: tuple[int, int, int],
        clip_axes: tuple[bool, bool, bool],
        reach: int,
        device: torch.device,
    ) -> None:
        self.shape = shape
        self.reach = reach
        nz, ny, nx = (s + 2 * reach for s in shape)
        self.words = -(-nx // 64)
        self.row = self.words * 64
        self.ny = ny
        self.bits = torch.zeros((nz, ny, self.words), dtype=torch.int64, device=device)
        inside = [slice(reach, reach + s) for s in shape]
        for z in range(nz):
            plane = torch.zeros((ny, self.row), dtype=torch.bool, device=device)
            if not clip_axes[1]:
                plane[: inside[1].start] = True
                plane[inside[1].stop :] = True
            if not clip_axes[2]:
                plane[:, : inside[2].start] = True
                plane[:, inside[2].stop :] = True
            if inside[0].start <= z < inside[0].stop:
                if occupancy is not None:
                    part = occupancy[z - reach].to(device, torch.bool)
                    plane[inside[1], inside[2]] = part
            elif not clip_axes[0]:
                plane[:] = True
            self.bits[z] = self._pack(plane)
        self.flat = self.bits.view(-1)
        # Anchors lie on the unpadded grid.
        columns = torch.zeros((1, self.row), dtype=torch.bool, device=device)
        columns[:, inside[2]] = True
        self.anchors = self._pack(columns)[0]

    @staticmethod
    def _pack(rows: torch.Tensor) -> torch.Tensor:
        """Pack (N, 64 k) bools into (N, k) words, voxel x at bit x mod 64."""
        weight = 1 << torch.arange(8, device=rows.device)
        octets = (rows.view(len(rows), -1, 8) * weight).sum(-1).to(torch.uint8)
        return octets.contiguous().view(torch.int64)

    def flatten(self, zyx: torch.Tensor) -> torch.Tensor:
        """Flat bit offsets of (..., 3) voxel offsets."""
        z, y, x = zyx.long().unbind(-1)
        return (z * self.ny + y) * self.row + x

    def base(self, zyx: torch.Tensor) -> torch.Tensor:
        """Flat bit index of voxels of the unpadded grid."""
        return self.flatten(zyx + self.reach)

    def taken(self, at: torch.Tensor) -> torch.Tensor:
        """Whether the voxels at these flat bit indices are occupied."""
        return ((self.flat[at >> 6] >> (at & 63)) & 1).bool()

    def fill(self, at: torch.Tensor) -> None:
        """Occupy voxels, each of them free and given once."""
        self.flat.index_add_(0, at >> 6, 1 << (at & 63))

    def search(self, probe: torch.Tensor) -> torch.Tensor:
        """Anchors (z, y, x) at which none of the probe voxels is occupied."""
        nz, ny, _ = self.shape
        blocked = (~self.anchors).expand(nz, ny, -1).clone()
        for x in torch.unique(probe[:, 2]).tolist():
            layer: torch.Tensor | None = None
            for z, y in probe[probe[:, 2] == x, :2].tolist():
                z0, y0 = self.reach + z, self.reach + y
                part = self.bits[z0 : z0 + nz, y0 : y0 + ny]
                layer = part.clone() if layer is None else layer.bitwise_or_(part)
            assert layer is not None
            # Bit b of the result is bit b + x of the row.
            word, bit = divmod(x, 64)
            low = _shift_words(layer, word)
            if bit:
                high = _shift_words(layer, word + 1)
                low = (low >> bit) & ((1 << (64 - bit)) - 1)
                low |= high << (64 - bit)
            blocked |= low
        free = torch.nonzero(blocked != -1)
        if not len(free):
            return free
        word = blocked[free[:, 0], free[:, 1], free[:, 2]]
        del blocked
        bit = torch.arange(64, device=word.device)
        found = []
        for some, w in zip(free.split(_WORD_CHUNK), word.split(_WORD_CHUNK)):
            which, bit_at = torch.nonzero((w[:, None] >> bit) & 1 == 0, as_tuple=True)
            at = some[which]
            at[:, 2] = at[:, 2] * 64 + bit_at - self.reach
            found.append(at)
        return torch.cat(found)

    def unpack(self) -> torch.Tensor:
        """The unpadded occupancy, a bool volume on the CPU."""
        nz, ny, nx = self.shape
        out = torch.empty(self.shape, dtype=torch.bool)
        shifts = torch.arange(8, device=self.bits.device, dtype=torch.uint8)
        for z in range(nz):
            words = self.bits[self.reach + z, self.reach : self.reach + ny]
            octets = words.contiguous().view(torch.uint8)
            bits = ((octets[..., None] >> shifts) & 1).bool().view(ny, -1)
            out[z] = bits[:, self.reach : self.reach + nx].cpu()
        return out


def _shift_words(rows: torch.Tensor, by: int) -> torch.Tensor:
    """Word w + `by` of each row at word w. Nothing is read past an end that an
    anchor on the unpadded grid could reach."""
    if by == 0:
        return rows
    out = torch.zeros_like(rows)
    if abs(by) < rows.shape[-1]:
        if by > 0:
            out[..., :-by] = rows[..., by:]
        else:
            out[..., -by:] = rows[..., :by]
    return out


def _search_probe(test: torch.Tensor) -> torch.Tensor:
    """About `_SEARCH_PROBES` voxels spread evenly over one footprint, on few
    distinct x, since each x costs a shift of the whole volume."""
    step = max(1, round((len(test) / _SEARCH_PROBES) ** (1 / 3)))
    lattice = test[(test % step == 0).all(1)]
    return lattice if len(lattice) else test[:_SEARCH_PROBES]


def pack_saturated_3d(
    species_masks: list[torch.Tensor],
    species_idx: torch.Tensor,
    grid_shape: tuple[int, int, int],
    voxel_size: float,
    occupancy: torch.Tensor | None = None,
    gap: float = 0.0,
    n_orientations: int = 256,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    clip_axes: tuple[bool, bool, bool] = (False, False, False),
    pool_factor: int = 1,
    canvas_shape: tuple[int, int, int] | None = None,
    species_orientations: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack molecular footprints until no further copy fits.

    Species are placed in order of decreasing footprint, each until its
    candidates run out or until it fits nowhere in any of its orientations.

    Parameters
    ----------
    species_masks : list of torch.Tensor
        Per species, a footprint from `build_species_mask`, at the render voxel
        size ``voxel_size / pool_factor``.
    species_idx : torch.Tensor
        Species of each candidate copy, shape (N,).
    grid_shape : tuple of int
        (Z, Y, X) of the packing grid.
    voxel_size : float
        Of the packing grid, Å.
    occupancy : torch.Tensor, optional
        Boolean (Z, Y, X), True where nothing may be placed. Not modified.
        Default None (empty).
    gap : float, optional
        Clearance kept around every copy, Å: no voxel of a neighbour, or of
        `occupancy`, comes within this distance of one of its own. Larger
        values pack less densely. It acts in steps of the voxel grid, and below
        one render voxel it has no effect. Default 0 (contact allowed).
    n_orientations : int, optional
        Orientations drawn per species. Fewer are drawn where a species'
        footprints would take more than about 4 GiB. Default 256.
    seed : int, optional
        Seeds every draw. The packing also depends on the type of `device`.
        Default None draws from the global torch stream.
    device : str or torch.device, optional
        Where the packing runs. Default "cpu".
    clip_axes : tuple of bool, optional
        (z, y, x). True lets a copy extend past that wall, with its origin
        still inside. Default all False.
    pool_factor : int, optional
        Render voxels per packing voxel, per axis. Default 1.
    canvas_shape : tuple of int, optional
        (Z, Y, X) of the render grid. Default ``grid_shape * pool_factor``.
    species_orientations : sequence of torch.Tensor or None, optional
        Per species, source poses (unit quaternions, shape (m, 4), roma
        ``xyzw``) whose viewing directions its orientations are drawn from,
        each with a uniform in-plane angle
        (`~specter.rotations.resample_viewing_directions`). None for uniform
        orientations. Default None: every species uniform.

    Returns
    -------
    coords : torch.Tensor
        Position of each copy's origin (x, y, z), Å, shape (M, 3), in the
        convention of `~specter.arrays.insert_particles_into_micrograph`.
    rotations : torch.Tensor
        Shape (M, 3, 3).
    accepted_idx : torch.Tensor
        Indices into `species_idx`, shape (M,).
    occupancy : torch.Tensor
        The updated occupancy, on the CPU.
    """
    if gap < 0:
        raise ValueError(f"gap={gap} must not be negative")
    render_voxel = voxel_size / pool_factor
    if 0 < gap < render_voxel:
        warnings.warn(
            f"gap={gap:g} A is below the {render_voxel:g} A voxel and has no effect.",
            stacklevel=2,
        )
    canvas = tuple(
        int(c) for c in (canvas_shape or [g * pool_factor for g in grid_shape])
    )
    if tuple(-(-c // pool_factor) for c in canvas) != tuple(grid_shape):
        raise ValueError(
            f"grid_shape {tuple(grid_shape)} does not tile canvas_shape {canvas} at "
            f"pool_factor {pool_factor}"
        )
    device = torch.device(device)
    species_idx = species_idx.detach().cpu()
    sizes = [int(m.sum()) for m in species_masks]
    present = torch.unique(species_idx).tolist()
    order = sorted((s for s in present if sizes[s] > 0), key=lambda s: -sizes[s])

    # The farthest any tested voxel lies from its anchor.
    gap_voxels = gap / render_voxel
    half = [cube_mask(species_masks[s], math.ceil(gap_voxels)).shape[0] for s in order]
    reach = max(half, default=1) // 2 // pool_factor + 2
    grid = _BitGrid(occupancy, tuple(grid_shape), clip_axes, reach, device)  # type: ignore[arg-type]
    generator = torch.Generator(device=device)
    generator.manual_seed(int(torch.randint(2**62, (1,))) if seed is None else seed)
    # A packing voxel can hang over the canvas's far face, which the bits
    # cannot show; such a wall is tested on the render grid as well.
    overhang = [
        i
        for i in range(3)
        if not clip_axes[i] and grid_shape[i] * pool_factor > canvas[i]
    ]
    shape_t = torch.tensor(grid_shape, device=device)
    canvas_t = torch.tensor(canvas, device=device)

    out_voxel: list[torch.Tensor] = []
    out_origin: list[int] = []
    out_rot: list[torch.Tensor] = []
    out_row: list[torch.Tensor] = []

    def pack_species(s: int) -> None:
        """Place one species' candidates until they run out or no more fit."""
        o = _orient(
            species_masks[s],
            gap_voxels,
            n_orientations,
            pool_factor,
            device,
            None if seed is None else derive_seed(seed, s),
            None if species_orientations is None else species_orientations[s],
        )
        rows = torch.nonzero(species_idx == s)[:, 0]
        n = len(o.rotations)
        body, test = grid.flatten(o.body), grid.flatten(o.test)
        n_test = o.test_start[1:] - o.test_start[:-1]
        biggest = int(n_test.amax())
        apart = int(o.body.abs().amax()) + int(o.test.abs().amax())
        u = torch.rand((n, _PROBE_STAGES[-1]), device=device, generator=generator)
        probe = test[o.test_start[:-1, None] + (u * n_test[:, None]).long()]
        placed = 0

        def on_canvas(at: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
            last = at * pool_factor + o.fine_hi[which]
            return (last < canvas_t)[:, overhang].all(1)

        def screen(
            at: torch.Tensor, which: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Drop copies with an occupied voxel among their probes."""
            done = 0
            for stop in _PROBE_STAGES:
                size = _GATHER_CHUNK // (stop - done)
                keep = [
                    ~grid.taken(grid.base(a)[:, None] + probe[w, done:stop]).any(1)
                    for a, w in zip(at.split(size), which.split(size))
                ]
                k = torch.cat(keep)
                at, which, done = at[k], which[k], stop
            return at, which

        def fits(base: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
            """Copies whose whole footprint is free."""
            kept = []
            everything = torch.arange(len(base), device=device)
            for k in everything.split(max(1, _GATHER_CHUNK // biggest)):
                at, owner = _expand(o.test_start, which[k])
                bad = torch.zeros(len(k), dtype=torch.bool, device=device)
                bad[owner[grid.taken(base[k][owner] + test[at])]] = True
                kept.append(k[~bad])
            return torch.cat(kept) if kept else everything

        def place(at: torch.Tensor, which: torch.Tensor, most: int) -> int:
            """Place copies in the order given, skipping those that do not fit."""
            nonlocal placed
            most = min(most, len(rows) - placed)
            count = 0
            while len(at) and count < most:
                k = fits(grid.base(at[:_HEAD]), which[:_HEAD])
                head, head_o = at[k], which[k]
                # The copies no earlier one could touch go in together. The
                # others are tested again with these in place.
                near = (head[:, None] - head[None]).abs().amax(-1) <= apart
                first = ~near.tril(-1).any(1)
                win = torch.nonzero(first)[:, 0][: most - count]
                index, owner = _expand(o.body_start, head_o[win])
                grid.fill(grid.base(head[win])[owner] + body[index])
                w = head_o[win].cpu()
                out_voxel.append(head[win].cpu())
                out_origin.extend([o.origin] * len(win))
                out_rot.append(o.rotations[w])
                out_row.append(rows[placed : placed + len(win)])
                placed += len(win)
                count += len(win)
                at = torch.cat([head[~first], at[_HEAD:]])
                which = torch.cat([head_o[~first], which[_HEAD:]])
            return count

        # Random draws, few while most succeed and more as the volume fills.
        rate, full = 1.0, _MAX_BATCH[device.type]
        while placed < len(rows):
            batch = int(min(max(1024.0, 1.5 * (len(rows) - placed) / rate), full))
            at = torch.rand((batch, 3), device=device, generator=generator)
            at = torch.minimum((at * shape_t).long(), shape_t - 1)
            which = torch.randint(n, (batch,), device=device, generator=generator)
            if overhang:
                k = on_canvas(at, which)
                at, which = at[k], which[k]
            gained = place(*screen(at, which), len(rows))
            rate = max(gained, 0.5) / batch
            if batch == full and gained <= _DRAW_GAIN * placed:
                break

        # Then a share of the orientations, each at every voxel.
        most = max(16, _SEARCH_SHARE * placed // n)
        queue = deque(range(min(n, _SEARCH_ORIENTATIONS)))
        while queue and placed < len(rows):
            q = queue.popleft()
            part = o.test[int(o.test_start[q]) : int(o.test_start[q + 1])]
            at = grid.search(_search_probe(part))
            at = at[torch.randperm(len(at), device=device, generator=generator)]
            which = torch.full((len(at),), q, device=device)
            if overhang:
                k = on_canvas(at, which)
                at, which = at[k], which[k]
            if place(*screen(at, which), most) >= most:
                queue.append(q)

    for s in order:
        pack_species(s)

    occupied = grid.unpack()
    if not out_voxel:
        return (
            torch.empty((0, 3)),
            torch.empty((0, 3, 3)),
            torch.empty((0,), dtype=torch.long),
            occupied,
        )
    coords = _placement_positions(
        torch.cat(out_voxel).numpy(),
        np.asarray(out_origin, dtype=np.int64)[:, None],
        canvas,
        render_voxel,
        pool_factor,
    )
    return (
        torch.tensor(coords, dtype=torch.float32),
        torch.cat(out_rot).to(torch.float32),
        torch.cat(out_row),
        occupied,
    )
