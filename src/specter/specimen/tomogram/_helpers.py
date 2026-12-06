"""Module-level geometry/placement helpers for TomogramSpecimenGenerator."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from scipy import ndimage

from ...arrays import clip_insert_bounds
from ...arrays import insert_particles_into_micrograph
from ...rotations import fold_subvoxel_offsets
from ...rotations import rotate_volume
from ..membrane import MembraneGenerator
from ...random_seed import derive_seed


#: `derive_seed` keys of a tomogram's random streams, one per stage, so that
#: no two stages draw the same numbers from one seed.
SEED_FILLER_POOL = 0
SEED_PROTEIN_PACKING = 1
SEED_CARBON_FILM = 2
SEED_CARBON_HOLES = 3
SEED_BEAD_PACKING = 4
SEED_BEAD_RADII = 5
SEED_MEMBRANE_PACKING = 6
SEED_FILAMENTS = 7
SEED_MICROTUBULES = 8
#: Keyed further by ``(entry, copy)``, one stream per membrane instance.
SEED_MEMBRANE_INSTANCES = 9


def _stage_seed(seed: int | None, stage: int) -> int | None:
    """The seed of one of a tomogram's stages, or None for an unseeded build."""
    return None if seed is None else derive_seed(seed, stage)


def _wants_atom_species(parameterization: str) -> bool:
    """Whether to spend a gemmi bond-topology pass on a structure.

    The Shtyrov parameterization fits scattering factors per BONDED SPECIES
    (e.g. ``"C(HHHC)"``), so it can only do better than plain per-element
    factors when the bond topology is actually available. Computing it
    roughly doubles per-structure parse time and is wasted for Kirkland/
    Lobato, which are per-element by construction.

    Structures with no resolvable topology (legacy PDB format, isolated
    ions) degrade on their own: `PDB.get_atom_species` returns None for
    those atoms and `PotentialBuilder` falls back to Peng per-element
    factors for exactly them.
    """
    return parameterization == "shtyrov"


def _insert_instance_labels(
    binarized: torch.Tensor,
    positions: torch.Tensor,
    voxel_size: float,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Stamp per-instance integer labels into a shared label volume.
    `binarized` is moved to `labels`' own device (not the
    other way around) -- `labels` is the shared, potentially large
    accumulator (see TomogramSpecimenGenerator's own `accumulator_device`
    docstring), `binarized` is one small per-chunk rotated result."""
    device = labels.device
    binarized = binarized.to(device)
    N, Zp, Yp, Xp = binarized.shape
    Z, Y, X = labels.shape
    # One host transfer per chunk, not three device syncs per instance --
    # same reasoning as `arrays._stamp._insert_all`'s own loop.
    centres = _canvas_indices(positions, (Z, Y, X), voxel_size).cpu().tolist()
    for i, (cz_index, cy_index, cx_index) in enumerate(centres):
        bounds = clip_insert_bounds(
            (cz_index, cy_index, cx_index), (Zp, Yp, Xp), (Z, Y, X)
        )
        if bounds is None:
            continue
        dst, src = bounds
        chunk = binarized[i][src]
        labels[dst] = torch.where(chunk > 0, chunk, labels[dst])

    return labels


_INSTANCE_LABEL_REL_THRESHOLD = 0.01


def _insert_rotated_copies(
    template: torch.Tensor,
    theta: torch.Tensor,
    positions: torch.Tensor,
    instance_ids: torch.Tensor,
    volume: torch.Tensor,
    instance_labels: torch.Tensor,
    voxel_size: float,
    chunk_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rotate one template per instance, insert the copies into `volume` and
    their binarized footprints into `instance_labels`, a chunk at a time.

    Shared by the protein stage (`_render_species_pool`) and filament/
    microtubule rendering (`_render_filament_instances`). A voxel is
    labelled where the rotated copy exceeds `_INSTANCE_LABEL_REL_THRESHOLD`
    of the template's own peak.

    Parameters
    ----------
    template : torch.Tensor
        Potential template, shape (Z, Y, X), on the compute device.
    theta : torch.Tensor
        Affine matrices from `build_affine_matrix`, shape (N, 3, 4).
    positions : torch.Tensor
        Box-centred instance positions (x, y, z), A, shape (N, 3).
    instance_ids : torch.Tensor
        int32 instance ids, shape (N,).
    volume, instance_labels : torch.Tensor
        The shared canvas and its label volume.
    voxel_size : float
        Voxel size, A.
    chunk_size : int or None
        Instances rotated per batch; None rotates all N at once.

    Returns
    -------
    tuple of torch.Tensor
        The updated `volume` and `instance_labels`.
    """
    label_threshold = _INSTANCE_LABEL_REL_THRESHOLD * float(template.max())
    n_instances = positions.shape[0]
    step = chunk_size or n_instances
    # Each copy is stamped at a whole voxel and the sub-voxel rest of its
    # position rides on the rotation's own resample, so the copy and its
    # label land on the recorded position rather than up to half a voxel
    # from it. Folded once for all N, outside the chunk loop.
    theta, whole = fold_subvoxel_offsets(theta, positions, voxel_size, template.shape)
    for start in range(0, n_instances, step):
        end = min(start + step, n_instances)
        rotated = rotate_volume(template, theta[start:end], padding_mode="zeros")
        # Moved to the ACCUMULATOR's device (not necessarily the compute
        # device) right after the compute-heavy rotation -- only this small
        # per-chunk result crosses devices, never the shared canvas itself
        # (see `TomogramSpecimenGenerator`'s accumulator_device docstring).
        rotated = rotated.to(volume.device)
        volume = insert_particles_into_micrograph(
            rotated,
            whole[start:end],
            pixel_size=voxel_size,
            micrograph=volume,
        )
        binarized = (rotated > label_threshold).to(torch.int32) * instance_ids[
            start:end
        ].to(volume.device).view(-1, 1, 1, 1)
        instance_labels = _insert_instance_labels(
            binarized,
            whole[start:end],
            voxel_size=voxel_size,
            labels=instance_labels,
        )
    return volume, instance_labels


def _canvas_box_center(
    shape_zyx: tuple[int, ...], voxel_size: float
) -> tuple[float, float, float]:
    """Centre (x, y, z), Å, of a canvas of `shape_zyx` voxels.

    Voxel ``k`` of an axis of ``n`` is at ``(k - n // 2) * voxel_size``, so
    the canvas's faces are at ``-(n // 2 + 1/2)`` and ``n - n // 2 - 1/2``
    voxels: centred on the origin when ``n`` is odd and half a voxel below
    it when ``n`` is even. Passed to `pack_hard_spheres_3d` as
    `box_center`, with ``shape * voxel_size`` as its `box`, it puts the
    packer's walls on the faces of the canvas the spheres render into.
    """
    nz, ny, nx = shape_zyx
    return tuple(float(((n - 1) / 2 - n // 2) * voxel_size) for n in (nx, ny, nz))  # type: ignore[return-value]


def _snap_to_canvas_voxel(
    position_xyz: torch.Tensor, voxel_size: float
) -> torch.Tensor:
    """Positions (x, y, z), Å, moved to the nearest canvas voxel.

    The canvas puts voxel ``k`` at ``(k - n // 2) * voxel_size``, so a
    multiple of `voxel_size` is a voxel whatever the canvas's parity. A
    membrane instance is max-merged into the canvas a whole voxel at a time
    (`_insert_volume_max`), so its position is snapped here, once, before
    anything reads it: what its transmembrane picks are offset by, and what
    its labels and region masks are stamped at, is then where its density
    actually is rather than up to half a voxel per axis away.
    """
    return torch.round(position_xyz / voxel_size) * voxel_size


def _canvas_indices(
    positions_xyz: torch.Tensor,
    shape_zyx: tuple[int, ...],
    voxel_size: float,
) -> torch.Tensor:
    """Physical (x, y, z) positions, Å, ``(N, 3)`` -> ``(N, 3)`` absolute
    (z, y, x) indices of the canvas voxel nearest each, unclipped, in the
    canvas convention that voxel ``k`` of an axis of ``n`` is at
    ``(k - n // 2) * voxel_size`` (the indexing
    `insert_particles_into_micrograph` uses too). Pair it with
    `clip_insert_bounds`, which puts a local grid's voxel ``m // 2`` on the
    index returned: a `MembraneGenerator` grid holds its physical origin on
    that voxel (`membrane._field._centred_origin_xyz`), so the instance
    lands on its position exactly when that position is a canvas voxel
    (`_snap_to_canvas_voxel`)."""
    centre = torch.tensor([n // 2 for n in shape_zyx[:3]], device=positions_xyz.device)
    return torch.round(positions_xyz.flip(-1) / voxel_size).long() + centre


def _mask_at_positions(
    mask: torch.Tensor, positions_xyz: torch.Tensor, voxel_size: float
) -> torch.Tensor:
    """``mask`` read at the canvas voxel of each ``(N, 3)`` x, y, z position
    (`_canvas_indices`), clamped into the canvas, as an ``(N,)`` CPU bool."""
    index = _canvas_indices(positions_xyz, tuple(mask.shape), voxel_size)
    last = torch.tensor(mask.shape, device=index.device) - 1
    iz, iy, ix = torch.minimum(index.clamp(min=0), last).to(mask.device).unbind(1)
    return mask[iz, iy, ix].cpu()


def _position_to_center_index(
    position_xyz: tuple[float, float, float],
    shape_zyx: tuple[int, ...],
    voxel_size: float,
) -> tuple[int, int, int]:
    """`_canvas_indices` for one position."""
    z, y, x = _canvas_indices(
        torch.tensor([position_xyz], dtype=torch.float64), shape_zyx, voxel_size
    )[0].tolist()
    return z, y, x


def _insert_volume_max(
    volume: torch.Tensor,
    local: torch.Tensor,
    position_xyz: tuple[float, float, float],
    voxel_size: float,
) -> torch.Tensor:
    """Max-merge `local` (physical (0,0,0) on its voxel ``m // 2``, the
    same convention as `volume`) into `volume`, its origin on the canvas
    voxel nearest `position_xyz` (see `_position_to_center_index`). `local` is
    moved to `volume`'s own device (not the other way around) -- `volume`
    is the shared, potentially large accumulator (see
    TomogramSpecimenGenerator's own `accumulator_device` docstring),
    `local` is one membrane instance's own (much smaller) working grid."""
    center_zyx = _position_to_center_index(
        position_xyz, tuple(volume.shape), voxel_size
    )
    bounds = clip_insert_bounds(center_zyx, local.shape, volume.shape)
    if bounds is None:
        return volume
    dst, src = bounds
    volume[dst] = torch.maximum(volume[dst], local[src].to(volume.device))
    return volume


# Voxel budget for building an exclusion_distance_field/sampling_mask (see
# _resolve_exclusion_field_grid) -- scipy's distance_transform_edt over the
# WHOLE box is the dominant cost of packing at production scale regardless
# of how sparse the actual "forbidden" voxels are (confirmed directly:
# ~12 minutes and tens of GB of resident memory for one rebuild on a
# 4.5-billion-voxel box, with only ~90 small spheres actually occupied).
#
# Sized against the same 12 GiB host-RAM budget as MembraneGenerator's own
# _MAX_FIELD_VOXELS, but converted through this path's OWN measured cost
# rather than inheriting that one's voxel count: a single scipy EDT here
# (float64 out -> float32 tensor, plus the bool mask) instead of the field
# generator's two-plus-internals, and no cupy path. Measured at a flat 49
# bytes/voxel of peak RSS above baseline (16M/54M/128M/202M-voxel boxes with
# ~90 sparse obstacles: 49.0 at every size, 22 s at 202M).
#
# 12 GiB / 49 B = 263M, so the pre-existing 200M is already inside budget
# (~9.8 GB) and is left alone -- the budget is a ceiling, not a target, and
# raising it would only make packing slower for no accuracy the placements
# actually need. Internal on purpose, same as the membrane budget: it
# describes the machine, not the specimen.
_MAX_EXCLUSION_FIELD_VOXELS = 200_000_000

# Voxel budget for protein packing's own occupancy grid, above which
# `packing_voxel_size=None` coarsens the collision grid automatically. One
# byte per voxel, so this is a ~1 GB host allocation.
#
# Deliberately well above _MAX_EXCLUSION_FIELD_VOXELS: a 200x1200x1200 box at
# 5 A is 288M voxels and must NOT trigger, since coarsening it would cost
# density on a configuration that already fits comfortably. What this is for
# is the regime where packing natively is not merely slow but impossible --
# a 1 A production box needs a 36 GB occupancy grid and a 20 GB rotation
# cache for a single 243 A species.
_MAX_PACKING_GRID_VOXELS = 1_000_000_000


def _resolve_exclusion_field_grid(
    target_shape: tuple[int, int, int], voxel_size: float
) -> tuple[float, tuple[int, int, int], int]:
    """
    Coarsen ``(voxel_size, target_shape)`` for exclusion-field construction if
    the box exceeds ``_MAX_EXCLUSION_FIELD_VOXELS`` voxels.

    Safe to do because ``pack_hard_spheres_3d``'s own
    ``exclusion_distance_field``/``field_voxel_size`` mechanism is already
    documented to support (and trilinearly sample) a coarser grid than the
    box's own placement precision -- gap/radii here are tens of Å,
    while ``voxel_size`` can be a small fraction of one; that docstring's own
    empirical finding ("a couple of Å of bleed at field_voxel_size=5
    for gap=2, vanishing by field_voxel_size=2") already characterizes exactly
    this tradeoff. This just exploits a capability that was always
    available but never used before now (``field_voxel_size`` was always
    passed equal to ``voxel_size``).

    Returns
    -------
    field_voxel_size : float
        Coarsened voxel size, Å (equals ``voxel_size`` if no
        coarsening was needed).
    field_shape : tuple of int
        Coarsened grid shape, ``ceil(target_shape / factor)`` per axis.
    factor : int
        Integer downsampling factor (1 if no coarsening was needed).
    """
    return _coarsen_grid_to_budget(
        target_shape, voxel_size, _MAX_EXCLUSION_FIELD_VOXELS
    )


def _coarsen_grid_by(
    target_shape: tuple[int, int, int], voxel_size: float, factor: int
) -> tuple[float, tuple[int, int, int], int]:
    """Coarsen a grid by an integer ``factor``: ``(voxel, ceil(shape / factor), factor)``."""
    shape = tuple(math.ceil(s / factor) for s in target_shape)
    return voxel_size * factor, shape, factor  # type: ignore[return-value]


def _coarsen_grid_to_budget(
    target_shape: tuple[int, int, int], voxel_size: float, max_voxels: int
) -> tuple[float, tuple[int, int, int], int]:
    """
    Coarsen ``(voxel_size, target_shape)`` by the smallest integer factor
    that brings the voxel count to at most ``max_voxels`` (per-axis factor
    ``ceil((n / max_voxels) ** (1/3))``); returned unchanged, with factor 1,
    when the grid already fits.
    """
    n = target_shape[0] * target_shape[1] * target_shape[2]
    if n <= max_voxels:
        return voxel_size, target_shape, 1
    factor = max(1, math.ceil((n / max_voxels) ** (1.0 / 3.0)))
    return _coarsen_grid_by(target_shape, voxel_size, factor)


# Fine voxels pooled per slab in `_downsample_mask_maxpool`: 256 MiB as
# float32.
_MAXPOOL_SLAB_VOXELS = 1 << 26


def _downsample_mask_maxpool(
    mask: torch.Tensor, factor: int, field_shape: tuple[int, int, int]
) -> torch.Tensor:
    """
    Coarsen a boolean mask by ``factor`` via max-pooling.

    ``ceil_mode=True`` so a coarse voxel is True if ANY of its
    constituent fine voxels is True -- a permissive/growing bias (the
    coarse "allowed" region can only be equal to or larger than the true
    fine one), matching the same direction of approximation
    ``pack_hard_spheres_3d``'s own coarse-field tolerance already accepts
    (see ``_resolve_exclusion_field_grid``), rather than a stricter
    erosion that risks losing thin true region.

    Pooled a z-slab at a time: ``max_pool3d`` takes no bool input, and
    converting the whole mask to float32 first held a copy four times the
    mask's size -- 25 GiB at the 2 A production grid (750x3000x3000), the
    largest transient of the build. Each slab spans a whole number of
    pooling windows along z, so every coarse voxel sees exactly the fine
    voxels it saw before and the result is identical.
    """
    pooled = torch.empty(field_shape, dtype=torch.bool, device=mask.device)
    plane = max(1, mask.shape[1] * mask.shape[2])
    windows_per_slab = max(1, _MAXPOOL_SLAB_VOXELS // (plane * factor))
    slab_z = windows_per_slab * factor
    for z0 in range(0, mask.shape[0], slab_z):
        slab = F.max_pool3d(
            mask[z0 : z0 + slab_z].to(torch.float32)[None, None],
            kernel_size=factor,
            stride=factor,
            ceil_mode=True,
        )[0, 0]
        k0 = z0 // factor
        pooled[k0 : k0 + slab.shape[0]] = slab > 0
    assert tuple(pooled.shape) == field_shape
    return pooled


def _allowed_region_exclusion_field(
    allowed: torch.Tensor,
    target_shape: tuple[int, int, int],
    voxel_size: float,
) -> tuple[torch.Tensor, torch.Tensor, float, tuple[float, float, float]]:
    """
    Build the sampling mask and clearance field `pack_hard_spheres_3d`
    takes from a boolean ``allowed`` mask on the render grid.

    The grid is coarsened per `_resolve_exclusion_field_grid`, ``allowed``
    max-pooled onto it (`_downsample_mask_maxpool`), and the clearance is
    the Euclidean distance, in Å, from each allowed voxel to the nearest
    forbidden one.

    Parameters
    ----------
    allowed : torch.Tensor
        Boolean CPU mask, shape ``target_shape``; True where a centre may go.
    target_shape : tuple of int
        ``(Z, Y, X)`` render grid shape.
    voxel_size : float
        Render voxel size, Å.

    Returns
    -------
    allowed_field : torch.Tensor
        ``allowed`` on the (possibly coarsened) field grid.
    exclusion_field : torch.Tensor
        float32 clearance, Å, same shape as ``allowed_field``.
    field_voxel_size : float
        Voxel size of both fields, Å.
    field_origin : tuple of float
        Position (x, y, z), Å, of field voxel (0, 0, 0), for
        `pack_hard_spheres_3d`'s `field_origin`. Field voxel ``j`` pools
        render voxels ``[j * f, (j + 1) * f)``, which the canvas puts at
        ``(k - n // 2) * voxel_size``, so it sits at their mean, ``(j * f +
        (f - 1) / 2 - n // 2) * voxel_size``.
    """
    field_voxel_size, field_shape, field_factor = _resolve_exclusion_field_grid(
        target_shape, voxel_size
    )
    allowed_field = (
        _downsample_mask_maxpool(allowed, field_factor, field_shape)
        if field_factor > 1
        else allowed
    )
    exclusion_field = (
        torch.from_numpy(ndimage.distance_transform_edt(allowed_field.numpy())).float()
        * field_voxel_size
    )
    nz, ny, nx = target_shape
    half_block = (field_factor - 1) / 2
    field_origin = (
        (half_block - nx // 2) * voxel_size,
        (half_block - ny // 2) * voxel_size,
        (half_block - nz // 2) * voxel_size,
    )
    return allowed_field, exclusion_field, field_voxel_size, field_origin


# Bytes/voxel for each accumulator tensor (volume: float32, instance_labels
# + membrane_labels: int32 -- all 4 bytes/voxel, so this is just a
# multiplier for how many of these coexist at once).
_ACCUMULATOR_BYTES_PER_VOXEL = 4
_ACCUMULATOR_N_TENSORS = 3  # volume, instance_labels, membrane_labels

# Maximum fraction of a CUDA device's CURRENTLY FREE memory the canvas is
# allowed to consume before recommend_accumulator_device falls back to
# CPU -- deliberately conservative (not "however much fits"), since
# rendering/rotation on that SAME device need real memory too, at the
# same time as the canvas exists, not before/after it.
_ACCUMULATOR_GPU_BUDGET_FRACTION = 0.5


def recommend_accumulator_device(
    device: str | torch.device,
    target_shape: tuple[int, int, int],
) -> torch.device:
    """
    Suggest an `accumulator_device`: `device` itself if the canvas
    (`target_shape`'s voxel count x `_ACCUMULATOR_N_TENSORS` same-
    sized tensors) fits within `_ACCUMULATOR_GPU_BUDGET_FRACTION` of that
    device's currently free memory, "cpu" otherwise. Trivially "cpu"
    whenever `device` isn't CUDA (or CUDA isn't available at all) --
    nothing to decouple from in that case.

    Parameters
    ----------
    device : str or torch.device
        The generator's own compute device (rendering/rotation/field
        generation) -- NOT necessarily the same as the returned
        accumulator device once this recommends "cpu".
    target_shape : tuple of int
        (Z, Y, X) voxels -- the shape every accumulator tensor will be.

    Returns
    -------
    torch.device
    """
    device_t = torch.device(device)
    if device_t.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    n_voxels = target_shape[0] * target_shape[1] * target_shape[2]
    estimated_bytes = n_voxels * _ACCUMULATOR_BYTES_PER_VOXEL * _ACCUMULATOR_N_TENSORS
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device_t)
    if estimated_bytes > _ACCUMULATOR_GPU_BUDGET_FRACTION * free_bytes:
        return torch.device("cpu")
    return device_t


def resolve_accumulator_device(
    device: str | torch.device,
    accumulator_device: str | torch.device | Literal["auto"] | None,
    target_shape: tuple[int, int, int],
) -> torch.device:
    """
    Normalize an `accumulator_device` config value -- `None` matches
    `device` (the original, one-device behaviour, unchanged default);
    `"auto"` resolves via `recommend_accumulator_device`; anything else
    (a concrete device string/`torch.device`) is used exactly as given.
    """
    if accumulator_device is None:
        return torch.device(device)
    if accumulator_device == "auto":
        return recommend_accumulator_device(device, target_shape)
    return torch.device(accumulator_device)


def _instance_bounding_radius(generator: MembraneGenerator) -> float:
    """
    Bounding-sphere radius of a membrane instance, Å.

    Used for collision-rejecting random placement, so it bounds the
    organelle the generator drew and is generous for an elongated one.
    """
    return generator.bounding_radius


def _insert_shell_label(
    labels: torch.Tensor,
    shell_mask: torch.Tensor,
    instance_id: int,
    position_xyz: tuple[float, float, float],
    voxel_size: float,
) -> tuple[torch.Tensor, bool]:
    """Stamp `instance_id` into `labels` wherever `shell_mask` (same
    center-relative convention, see `_insert_volume_max`) is True, shifted
    by `position_xyz` -- FIRST-write-wins: a voxel already claimed by an
    earlier instance is never overwritten (unlike `_insert_instance_labels`
    above, which is last-write-wins -- harmless there since placed protein
    instances never spatially overlap by construction, but membrane
    instances are only collision-checked as bounding spheres, so an
    irregular shape extending past its own bounding-sphere estimate can
    still overlap another instance -- which instance "wins" that overlap
    must be a deliberate, deterministic choice).

    Returns
    -------
    (torch.Tensor, bool)
        The updated `labels`, and whether this instance's shell overlapped
        any voxel an earlier instance had already claimed.

    `shell_mask` is moved to `labels`' own device (not the other way
    around) -- see `_insert_volume_max`'s own docstring for why.
    """
    center_zyx = _position_to_center_index(
        position_xyz, tuple(labels.shape), voxel_size
    )
    bounds = clip_insert_bounds(center_zyx, shell_mask.shape, labels.shape)
    if bounds is None:
        return labels, False
    dst, src = bounds
    chunk = shell_mask[src].to(device=labels.device, dtype=labels.dtype) * instance_id
    overlap = bool(((chunk > 0) & (labels[dst] > 0)).any())
    labels[dst] = torch.where(labels[dst] > 0, labels[dst], chunk)
    return labels, overlap


def _insert_local_labels(
    labels: torch.Tensor,
    local_labels: torch.Tensor,
    id_offset: int,
    position_xyz: tuple[float, float, float],
    voxel_size: float,
) -> torch.Tensor:
    """Stamp a per-instance label volume rendered in one membrane
    instance's own local frame into the shared `labels` volume, shifted by
    `position_xyz` and with every id shifted by `id_offset`.

    The local ids are 1-based and local to their membrane
    (`MembraneGenerator.transmembrane_labels`), so `id_offset` is the
    shared counter's value before this instance's block was reserved.
    Same center-relative convention as `_insert_shell_label`, and
    FIRST-write-wins for the same reason: two membrane instances are only
    collision-checked as bounding spheres, so their rendered shapes -- and
    the proteins embedded in them -- can still overlap, and which one wins
    has to be deterministic rather than depend on iteration order.

    Parameters
    ----------
    labels : torch.Tensor
        Shared integer label volume, modified and returned.
    local_labels : torch.Tensor
        Integer labels in the membrane instance's own frame; 0 is empty.
    id_offset : int
        Added to every nonzero local id.
    position_xyz : tuple of float
        The membrane instance's own physical offset from the shared
        volume's center.
    voxel_size : float
        Angstroms per voxel.

    Returns
    -------
    torch.Tensor
        The updated `labels`.
    """
    center_zyx = _position_to_center_index(
        position_xyz, tuple(labels.shape), voxel_size
    )
    bounds = clip_insert_bounds(center_zyx, local_labels.shape, labels.shape)
    if bounds is None:
        return labels
    dst, src = bounds
    chunk = local_labels[src].to(device=labels.device, dtype=labels.dtype)
    chunk = torch.where(chunk > 0, chunk + id_offset, chunk)
    labels[dst] = torch.where(labels[dst] > 0, labels[dst], chunk)
    return labels
