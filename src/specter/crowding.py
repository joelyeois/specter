"""
Molecular crowding: `CrowdWithDuplicates` places rotated copies of one
template around a particle or across a micrograph, with the placement
filters (ice-surface adsorption, local ice thickness). The copies are
stamped by :func:`~specter.arrays.insert_particles_into_micrograph`.
"""

from __future__ import annotations


import math
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from ._device_module import DeviceModule
import roma
import torch

from .arrays import insert_particles_into_micrograph
from .arrays._padding import clip_insert_bounds
from .coords import poisson_disk_neighbors, poisson_disk_neighbors_3d
from .progress import track

from . import rotations
from .rotations import fold_subvoxel_offsets
from .rotations._stamp import add_rotated_rows_, rotated_rows_terms

if TYPE_CHECKING:
    from .ice import IceProfile

__all__ = [
    "poisson_disk_neighbors",
    "poisson_disk_neighbors_3d",
    "filter_by_z_density",
    "filter_by_local_z_density",
    "rotation_safe_crop",
    "CrowdWithDuplicates",
]


def _local_z_density_probs(
    z_pts: torch.Tensor,
    z_bot: torch.Tensor,
    z_top: torch.Tensor,
    sigma_frac: float = 0.05,
    peak_amplitude: float = 1.0,
    baseline: float = 0.1,
) -> torch.Tensor:
    """Keep-probability at each point's own z, per :func:`filter_by_local_z_density`.

    Factored out so a caller that needs the *mask* itself -- not just the
    filtered points -- can draw one and apply it consistently to several
    parallel arrays (e.g. coordinates and their committed rotations).
    """
    thickness = (z_top - z_bot).clamp(min=1e-6)
    sigma = (sigma_frac * thickness).clamp(min=1e-6)
    g1 = torch.exp(-0.5 * ((z_pts - z_bot) / sigma) ** 2)
    g2 = torch.exp(-0.5 * ((z_pts - z_top) / sigma) ** 2)
    probs = baseline + peak_amplitude * (g1 + g2)
    return (probs / probs.max()).clamp(0.0, 1.0)


def filter_by_local_z_density(
    pts: torch.Tensor,
    z_bot: torch.Tensor,
    z_top: torch.Tensor,
    sigma_frac: float = 0.05,
    peak_amplitude: float = 1.0,
    baseline: float = 0.1,
    curve_points: int = 200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Filter points against a two-Gaussian z-density profile whose peaks sit on
    each point's *own* ice surfaces.

    The general form of :func:`filter_by_z_density`, which places both peaks at
    a single global ``±z_length / 2``. Under an
    :class:`~specter.ice.IceProfile` the surfaces move with (x, y), so a global
    pair of peaks would put adsorbed particles at the mean surface rather than
    the local one -- in the thin regions of a wedge, outside the ice entirely.

    Parameters
    ----------
    pts : torch.Tensor
        Particle coordinates with shape (N, 3) containing (x, y, z) positions.
    z_bot : torch.Tensor
        Lower ice surface at each point's (x, y), shape (N,), in Å.
    z_top : torch.Tensor
        Upper ice surface at each point's (x, y), shape (N,), in Å.
    sigma_frac : float, optional
        Gaussian width as a fraction of the local thickness. Default is 0.05.
    peak_amplitude : float, optional
        Amplitude of Gaussian peaks at surfaces. Default is 1.0.
    baseline : float, optional
        Minimum probability in the bulk region. Default is 0.1.
    curve_points : int, optional
        Number of points for returning the probability curve along z.
        Default is 200.

    Returns
    -------
    pts_filtered : torch.Tensor
        Filtered points with shape (M, 3) where M <= N.
    z_distribution : torch.Tensor
        Probability density curve along z-axis with shape (curve_points,),
        evaluated at the mean surfaces.

    Notes
    -----
    The probability distribution is: P(z) = baseline + amplitude * (G1 + G2)
    where G1 and G2 are Gaussians centered at each point's own ``z_bot`` and
    ``z_top``. The profile models the adsorption of most particles to the
    air-water interfaces observed by cryo-electron tomography [1]_.

    References
    ----------
    .. [1] Noble, A. J., Dandey, V. P., Wei, H., Brasch, J., Chase, J.,
       Acharya, P., et al. (2018). Routine single particle CryoEM sample and
       grid characterization by tomography. *eLife*, 7, e34257.
       https://doi.org/10.7554/eLife.34257
    """
    if len(pts) == 0:
        return pts, torch.zeros(curve_points)

    probs = _local_z_density_probs(
        pts[:, 2], z_bot, z_top, sigma_frac, peak_amplitude, baseline
    )
    mask = torch.rand(len(probs)) < probs
    pts_filtered = pts[mask]

    # Curve along z, reported at the mean surfaces: with a profile there is no
    # single z-axis every point shares.
    z_min, z_max = float(z_bot.mean()), float(z_top.mean())
    sigma_curve = sigma_frac * (z_max - z_min)
    z_curve = torch.linspace(z_min, z_max, curve_points)
    g1_curve = torch.exp(-0.5 * ((z_curve - z_min) / sigma_curve) ** 2)
    g2_curve = torch.exp(-0.5 * ((z_curve - z_max) / sigma_curve) ** 2)
    p_curve = baseline + peak_amplitude * (g1_curve + g2_curve)
    z_distribution = (p_curve / p_curve.max()).clamp(0.0, 1.0)

    return pts_filtered, z_distribution


def filter_by_z_density(
    pts: torch.Tensor,
    z_length: float,
    sigma_frac: float = 0.05,
    peak_amplitude: float = 1.0,
    baseline: float = 0.1,
    curve_points: int = 200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Filter points based on a two-Gaussian z-density profile with peaks at the
    top and bottom of the z-range.

    Simulates particle distribution at ice-water interface where particles
    preferentially accumulate at top and bottom surfaces.

    A flat-slab wrapper around :func:`filter_by_local_z_density`, which takes
    the surfaces per point rather than as a single global pair.

    Parameters
    ----------
    pts : torch.Tensor
        Particle coordinates with shape (N, 3) containing (x, y, z) positions.
    z_length : float
        Thickness of the ice minus particle diameter.
    sigma_frac : float, optional
        Gaussian width as fraction of z_length. Default is 0.05.
    peak_amplitude : float, optional
        Amplitude of Gaussian peaks at surfaces. Default is 1.0.
    baseline : float, optional
        Minimum probability in the bulk region. Default is 0.1.
    curve_points : int, optional
        Number of points for returning the probability curve along z.
        Default is 200.

    Returns
    -------
    pts_filtered : torch.Tensor
        Filtered points with shape (M, 3) where M <= N.
    z_distribution : torch.Tensor
        Probability density curve along z-axis with shape (curve_points,).

    Notes
    -----
    The probability distribution is: P(z) = baseline + amplitude * (G1 + G2)
    where G1 and G2 are Gaussians centered at z_min and z_max respectively.

    References
    ----------
    .. [1] Noble, A. J., Dandey, V. P., Wei, H., Brasch, J., Chase, J.,
       Acharya, P., et al. (2018). Routine single particle CryoEM sample and
       grid characterization by tomography. *eLife*, 7, e34257.
       https://doi.org/10.7554/eLife.34257
    """
    if len(pts) == 0:
        return pts, torch.zeros(curve_points)
    ones = torch.ones(len(pts), dtype=pts.dtype, device=pts.device)
    return filter_by_local_z_density(
        pts,
        -z_length / 2 * ones,
        z_length / 2 * ones,
        sigma_frac=sigma_frac,
        peak_amplitude=peak_amplitude,
        baseline=baseline,
        curve_points=curve_points,
    )


#: Voxels per z-chunk of the radius grid :func:`rotation_safe_crop` builds.
#: 2**24 float32 is 64 MB, bounding a one-off measurement whose input can be
#: a whole micrograph-scale template.
_CROP_RADIUS_CHUNK_VOXELS = 2**24

#: Furthest :func:`fold_subvoxel_offsets` can move density, in voxels: half a
#: voxel on each of three axes.
_SUBVOXEL_SHIFT_REACH = math.sqrt(3.0) / 2


def support_radius(volume: torch.Tensor) -> float:
    """
    Distance from the box centre to the furthest nonzero voxel, in voxels.

    The centre is ``(n - 1) / 2`` on each axis, the point a rotation turns
    about. Evaluated a z-chunk at a time, so no whole-volume radius grid is
    held.

    Parameters
    ----------
    volume : torch.Tensor
        Template of shape ``(..., Z, Y, X)``.

    Returns
    -------
    float
        The radius, or -1.0 for an all-zero volume.
    """
    nz, ny, nx = volume.shape[-3:]
    axis_grid = [
        torch.arange(n, device=volume.device, dtype=torch.float32) - (n - 1) / 2
        for n in (nz, ny, nx)
    ]
    plane_r2 = axis_grid[1][:, None] ** 2 + axis_grid[2][None, :] ** 2
    furthest_r2 = -1.0
    chunk = max(1, _CROP_RADIUS_CHUNK_VOXELS // (ny * nx))
    for z0 in range(0, nz, chunk):
        occupied = volume[..., z0 : z0 + chunk, :, :] != 0
        if not bool(occupied.any()):
            continue
        r2 = plane_r2 + (axis_grid[0][z0 : z0 + chunk] ** 2)[:, None, None]
        furthest_r2 = max(
            furthest_r2, float(torch.where(occupied, r2, r2.new_zeros(())).amax())
        )
    return math.sqrt(furthest_r2) if furthest_r2 >= 0 else -1.0


def zero_outside_sphere_(volume: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Zero every voxel further than `radius` voxels from the box centre, in place.

    The centre is the one :func:`support_radius` measures from. A z-chunk at
    a time, as there.

    Parameters
    ----------
    volume : torch.Tensor
        ``(Z, Y, X)``; modified in place.
    radius : float
        Radius in voxels.

    Returns
    -------
    torch.Tensor
        `volume` itself.
    """
    nz, ny, nx = volume.shape[-3:]
    axis_grid = [
        torch.arange(n, device=volume.device, dtype=torch.float32) - (n - 1) / 2
        for n in (nz, ny, nx)
    ]
    plane_r2 = axis_grid[1][:, None] ** 2 + axis_grid[2][None, :] ** 2
    chunk = max(1, _CROP_RADIUS_CHUNK_VOXELS // (ny * nx))
    for z0 in range(0, nz, chunk):
        r2 = plane_r2 + (axis_grid[0][z0 : z0 + chunk] ** 2)[:, None, None]
        volume[..., z0 : z0 + chunk, :, :].masked_fill_(r2 > radius * radius, 0.0)
    return volume


def rotation_safe_crop(volume: torch.Tensor) -> torch.Tensor:
    """
    The smallest centred crop no rotation about the centre can move density
    out of.

    A rendered template is mostly empty: a molecule occupies a sphere, and
    the box around it has to be large enough for the *image*, not for the
    molecule. 6bdf at 384 px / 1 Å fills a 103-voxel radius, so rotating the
    whole box resamples 6.3x more voxels than the content needs, and stamps
    6.3x more zeros into the canvas. Cropping first is exact rather than an
    approximation: rotation preserves distance from the centre, so every
    voxel that could carry density into the crop started inside it, and
    everything outside was zero and rotates to zero. The crop also leaves room
    for the sub-voxel offset each copy is resampled with
    (:func:`fold_subvoxel_offsets`), so that shift cannot clip it either.

    Parameters
    ----------
    volume : torch.Tensor
        Template of shape ``(Z, Y, X)``.

    Returns
    -------
    torch.Tensor
        A contiguous centred crop, or `volume` itself when no axis can be
        cropped (density reaching the faces, or an all-zero template).

    Notes
    -----
    Each axis keeps its own parity, so the crop's centre stays where the
    original's was under both conventions that read one: ``grid_sample``
    places the geometric centre at ``(n - 1) / 2``, while
    :func:`~specter.arrays.clip_insert_bounds` positions index ``n // 2``.
    The two differ by half a voxel for an even axis, and a crop that changed
    parity would shift the duplicate by that half voxel.

    The radius is the true furthest occupied voxel, not the corner of the
    density's bounding box. The bounding box is three cheap reductions and
    needs no radius grid, but it over-estimates by the corner-to-sphere
    ratio -- 254 voxels against 207 for 6bdf -- and at the box sizes a
    particle stack actually runs at that is the difference between a useful
    crop and none at all (at 256 px, 254 rounds up to the box itself). The
    grid is materialised a z-chunk at a time and the answer cached by
    `CrowdWithDuplicates`, so it is paid once per template, not once per
    duplicate.
    """
    nz, ny, nx = volume.shape[-3:]
    furthest = support_radius(volume)
    if furthest < 0:
        return volume
    # Plus the interpolation's own reach. `rotate_volume` resamples
    # trilinearly, so an output voxel takes from the eight source voxels
    # around its preimage: an occupied voxel at radius R can therefore put
    # density at radius R + sqrt(3), one voxel diagonal further out.
    # Cropping at R alone clips that shell, which is not a rounding
    # difference -- it cost 20% of a blob's density in the test that pins
    # this. And plus the sub-voxel offset `fold_subvoxel_offsets` folds into
    # the same resample, at most half a voxel per axis.
    radius = furthest + math.sqrt(3.0) + _SUBVOXEL_SHIFT_REACH

    sides = []
    for n in (nz, ny, nx):
        side = math.ceil(2 * radius + 1)
        side += (n - side) % 2  # keep the axis's parity, so the centre holds
        sides.append(min(n, side))
    if sides == [nz, ny, nx]:
        return volume
    starts = [(n - s) // 2 for n, s in zip((nz, ny, nx), sides)]
    return volume[
        ...,
        starts[0] : starts[0] + sides[0],
        starts[1] : starts[1] + sides[1],
        starts[2] : starts[2] + sides[2],
    ].contiguous()


class CrowdWithDuplicates(DeviceModule):
    """
    Generates multiple duplicates of a 3D volume within a micrograph using
    Poisson-disk sampling for spatial placement and random rotations for orientation.
    Useful for simulating crowded particle distributions in cryo-EM datasets.

    The class supports 2D or 3D Poisson-disk sampling, optional chunked rotation
    for memory efficiency, and allows returning a complete micrograph with inserted
    particle duplicates.

    Parameters
    ----------
    V : torch.Tensor
        The 3D volume to be duplicated, shape (D, H, W).
    dx : float
        Voxel size of the volume, Å/pixel.
    min_distance : float
        Minimum separation between particle duplicates for Poisson-disk sampling, Å.
    nxy_out : int, optional
        Output micrograph size in xy dimensions (pixels). Defaults to V.shape[0].
    nz_out : int, optional
        Output micrograph size in z dimension (pixels). Defaults to V.shape[0].
    max_distance_z : float, optional
        Maximum extent in z for placing duplicates, Å. Defaults to V.shape[0] * dx + min_distance.
    max_distance_xy : float, optional
        Maximum extent in xy for placing duplicates, Å. Defaults to V.shape[0] * dx + min_distance.
    method : {'2d', '3d'}, optional
        Poisson-disk sampling method. '2d' samples in xy plane only (z=0),
        '3d' samples in full 3D volume. Default is '3d'.
    n_points : int or torch.inf, optional
        Maximum number of duplicates to generate. Default is infinity (fill volume).
    seed : {'origin', 'random'}, optional
        Initial placement seed:
            - 'origin': start at center (0,0,0)
            - 'random': start at a random location within the box
    chunk_size : int, optional
        Number of duplicate volumes to rotate per batch. Default 1. Rotating
        them all at once needs ~28 bytes of transient sampling grid per template
        voxel per duplicate, which a micrograph cannot afford, and batching them
        is free in both directions: wall time measured flat from 1 to 64 at
        micrograph scale while peak memory ran 0.55 GB to 30.1 GB. Raising this
        therefore only trades memory for nothing, and changes the order
        duplicates are summed into the accumulator, perturbing the output at
        float-rounding level.
    move_to_cpu : bool, optional
        If True, intermediate rotated volumes are moved to CPU to save GPU memory.
    progressbars : bool, optional
        If True, display progress bars for chunked operations.
    water_air_interface : bool, optional
        If True, applies a bimodal distribution along z-coordinates. Mimics the
        particle adsorption in cryo-EM ice-water interface.
    sigma_frac : float, optional
        Gaussian width as a fraction of the local ice thickness (or of
        ``max_distance_z`` when ``ice_profile`` is None), forwarded to
        :func:`~specter.crowding.filter_by_local_z_density`. Smaller pulls
        adsorbed particles into a tighter shell against each surface; larger
        spreads them further into the bulk. Only used when
        ``water_air_interface=True``. Default 0.05.
    peak_amplitude : float, optional
        Amplitude of the two Gaussians centered on each surface, forwarded to
        :func:`~specter.crowding.filter_by_local_z_density`. Only used when
        ``water_air_interface=True``. Default 1.0.
    baseline : float, optional
        Minimum keep-probability in the bulk, away from either surface,
        forwarded to :func:`~specter.crowding.filter_by_local_z_density` --
        the fraction of particles left floating free in solution rather than
        adsorbed. Only used when ``water_air_interface=True``. Default 0.1.
    ice_profile : IceProfile, optional
        Laterally varying ice geometry. When given, '3d' placement is gated on
        each candidate's own column: a placement whose particle would poke out
        of the local slab is rejected, and ``water_air_interface`` adsorbs to
        the local surfaces via
        :func:`~specter.crowding.filter_by_local_z_density` rather than to a
        single global pair. Default None (a slab filling ``max_distance_z``).
    particle_radius : float, optional
        Half-height in Å used for that fit test. Defaults to
        ``min_distance / 2``. Ignored when ``ice_profile`` is None.
    packing_backend : {'poisson_disk', 'shape'}, optional
        Placement algorithm. ``'poisson_disk'`` (default) is the original
        Bridson-sampled, bounding-sphere-exclusion placement above.
        ``'shape'`` instead packs via
        :func:`~specter.specimen.packing.pack_shapes_3d` -- the same
        Random-Sequential-Addition packer `TomogramSpecimenGenerator` uses,
        colliding the real rotated molecular footprint against a running
        occupancy grid instead of a bounding-sphere distance. Measured on
        specter's own benchmarks, bounding-sphere exclusion cannot exceed
        the density a molecule's envelope occupies within its own bounding
        sphere (~0.178 for a typical protein), while shape-aware RSA
        reaches physiological crowding densities (~0.2-0.25 volume
        fraction) on the same box -- see `pack_shapes_3d`'s own docstring
        for the measured numbers. Requires ``atom_coordinates``.

        ``ice_profile``-aware: the outside-ice region (per-column, from
        ``ice_profile.surfaces``) is pre-seeded into `pack_shapes_3d`'s own
        ``occupancy`` grid -- the same hook obstacles like membranes use --
        so a candidate that would land outside the local slab is a
        *rejected attempt* RSA retries within its budget, not an accepted
        instance thrown away afterward. ``water_air_interface`` then thins
        the resulting (already-jammed, already-confined) pack toward the
        local surfaces with the same two-Gaussian keep-probability
        `filter_by_local_z_density` uses, rather than biasing candidate
        placement itself: RSA saturates density everywhere it's allowed to
        land, so restricting *where* it draws from further wins nothing
        once occupancy already confines it.
    atom_coordinates : torch.Tensor, optional
        Atomic coordinates of the template molecule, shape (N, 3), in the
        molecule's own frame -- `specter.pdb.PDB.coordinates` is already
        centered the way this needs. Required (and used only) when
        ``packing_backend='shape'``, to rasterize the real footprint via
        `~specter.specimen.packing.build_species_mask` rather than
        colliding `V` itself (a rendered potential, not a binary shape).
    gap : float, optional
        Extra clearance baked into the shape-backend footprint mask, Å --
        forwarded to `build_species_mask`. Default 0.0. Ignored for
        ``packing_backend='poisson_disk'``, which uses `min_distance`
        instead.
    n_orientations : int, optional
        Size of the shape backend's per-species rotation cache, forwarded
        to `pack_shapes_3d`. Default 256. Ignored for ``'poisson_disk'``.
    packing_max_retries : int, optional
        Shape backend's attempts-per-instance ceiling, forwarded to
        `pack_shapes_3d` as ``max_retries``. This is the knob that sets
        achieved density -- see that function's own docstring for the
        measured density-vs-wall-time table. Default 1500. Ignored for
        ``'poisson_disk'``.
    packing_stall_patience : int, optional
        Shape backend's early-stop threshold, forwarded to `pack_shapes_3d`
        as ``stall_patience``. Default 5000. Ignored for
        ``'poisson_disk'``.
    packing_seed : int, optional
        Shape backend's RNG seed, forwarded to `pack_shapes_3d` as
        ``seed``. Distinct from ``seed`` above, which controls the
        poisson-disk backend's *starting point* strategy instead of an RNG
        seed. Default None. Ignored for ``'poisson_disk'``.
    n_candidates : int, optional
        Shape backend's candidate pool size (how many placement attempts
        RSA gets to work with before ``max_retries``/``stall_patience``
        cut it off). Default None: estimated as ``20 *
        grid_volume / footprint_volume``, clamped to [500, 200_000] --
        a rough oversampling factor, not a target count (RSA saturates
        well before exhausting the pool at realistic density). Ignored for
        ``'poisson_disk'``, which has its own ``n_points``.
    orientations : torch.Tensor, optional
        Source poses as unit quaternions, shape (m, 4), roma ``xyzw``. Each
        duplicate takes the viewing direction of one of them and a uniform
        in-plane angle (`rotations.resample_viewing_directions`), which
        reproduces a dataset's preferred orientations. The shape backend
        draws its rotation cache the same way. Default None: uniform
        orientations.

    Attributes
    ----------
    coords : torch.Tensor
        Coordinates of generated duplicates after Poisson-disk sampling.
    theta : torch.Tensor
        Affine rotation matrices for each duplicate.
    volumes : torch.Tensor
        Rotated duplicates ready for insertion into a micrograph.
    N : int
        Number of duplicates generated.

    References
    ----------
    .. [1] Bridson, R. (2007). Fast Poisson disk sampling in arbitrary
       dimensions. In *ACM SIGGRAPH 2007 Sketches* (p. 22). ACM.
       https://doi.org/10.1145/1278780.1278807
    .. [2] Shoemake, K. (1992). Uniform random rotations. In *Graphics Gems
       III (IBM Version)* (pp. 124–132). Elsevier.
       https://doi.org/10.1016/B978-0-08-050755-2.50036-1
    .. [3] Noble, A. J., Dandey, V. P., Wei, H., Brasch, J., Chase, J.,
       Acharya, P., et al. (2018). Routine single particle CryoEM sample and
       grid characterization by tomography. *eLife*, 7, e34257.
       https://doi.org/10.7554/eLife.34257
    """

    def __init__(
        self,
        V: torch.Tensor,
        dx: float,
        min_distance: float,
        nxy_out: int | None = None,
        nz_out: int | None = None,
        max_distance_z: float | None = None,
        max_distance_xy: float | None = None,
        method: Literal["2d", "3d"] = "3d",
        n_points: int | float = torch.inf,
        seed: Literal["origin", "random"] = "origin",
        chunk_size: int = 1,
        move_to_cpu: bool = False,
        progressbars: bool = True,
        water_air_interface: bool = False,
        sigma_frac: float = 0.05,
        peak_amplitude: float = 1.0,
        baseline: float = 0.1,
        ice_profile: "IceProfile | None" = None,
        particle_radius: float | None = None,
        packing_backend: Literal["poisson_disk", "shape"] = "poisson_disk",
        atom_coordinates: torch.Tensor | None = None,
        gap: float = 0.0,
        n_orientations: int = 256,
        packing_max_retries: int = 1500,
        packing_stall_patience: int = 5000,
        packing_seed: int | None = None,
        n_candidates: int | None = None,
        orientations: torch.Tensor | None = None,
    ):
        super().__init__()
        if packing_backend == "shape" and atom_coordinates is None:
            raise ValueError(
                "packing_backend='shape' requires atom_coordinates (the "
                "template's real atomic coordinates, used to rasterize its "
                "footprint) -- pass the PDB's own PDB.coordinates."
            )
        self.packing_backend = packing_backend
        self.atom_coordinates = atom_coordinates
        self.gap = gap
        self.n_orientations = n_orientations
        self.packing_max_retries = packing_max_retries
        self.packing_stall_patience = packing_stall_patience
        self.packing_seed = packing_seed
        self.n_candidates = n_candidates
        self.orientations = orientations

        self.register_buffer("V", V)
        self.dx = dx
        self.n = V.shape[0]
        self.min_distance = min_distance
        self.poisson_disc_method = method
        self.n_points = n_points
        self.seed = seed
        # Rotating a duplicate costs ~28 bytes per template voxel (the
        # (B, Z, Y, X, 3) sampling grid plus the resampled output), so rotating
        # them all at once is what a micrograph cannot afford: 864 duplicates of
        # a 256^3 template asks for 60 GiB in one allocation.
        #
        # 1 by default because batching these is free in both directions --
        # measured at micrograph scale, wall time is flat from 1 to 64
        # (86.9-88.9 s) while peak memory runs 0.55 GB to 30.1 GB. So a larger
        # value only ever trades memory for nothing. Raising it also perturbs
        # the output at float-rounding level (~4e-6 relative, measured), since
        # it changes the order duplicates are summed into the accumulator.
        self.chunk_size = chunk_size
        self.move_to_cpu = move_to_cpu
        self.progressbars = progressbars
        self.water_air_interface = water_air_interface
        self.sigma_frac = sigma_frac
        self.peak_amplitude = peak_amplitude
        self.baseline = baseline
        self.ice_profile = ice_profile
        # min_distance is the caller's own estimate of how much room one
        # particle needs -- `MicrographSpecimenGenerator`'s callers pass
        # `pdb.max_diameter` -- so half of it is the particle's radius.
        self.particle_radius = (
            particle_radius if particle_radius is not None else min_distance / 2
        )

        if nz_out is None:
            nz_out = self.n
        self.nz_out = nz_out
        if nxy_out is None:
            nxy_out = self.n
        self.nxy_out = nxy_out

        if max_distance_xy is None:
            max_distance_xy = self.n * dx + min_distance
        self.max_distance_xy = max_distance_xy
        if max_distance_z is None:
            max_distance_z = self.n * dx + min_distance
        self.max_distance_z = max_distance_z

    def generate_coordinates(self) -> None:
        """
        Generate coordinates of duplicates.

        Dispatches on `packing_backend`. For ``'shape'``, see
        `_generate_coordinates_shape`. For ``'poisson_disk'`` (default):
        '2d' sampling places points in the xy plane and sets z to 0; '3d'
        sampling places points in the full 3D volume. Coordinates are
        stored in `self.coords`.
        """
        if self.packing_backend == "shape":
            self._generate_coordinates_shape()
            return
        if self.poisson_disc_method == "2d":
            # The sampler works in the units of `min_distance`, Angstrom, and
            # its coordinates are read as Angstrom downstream, so the box must
            # be too: passing `nxy_out` in pixels confined the duplicates to
            # the central 1 / dx of the box's width.
            extent = self.nxy_out * self.dx
            coords = poisson_disk_neighbors(
                self.min_distance,
                n_points=self.n_points,
                box=(extent, extent),
                seed=self.seed,
            )
            # add z-coordinates
            zeros = torch.zeros((coords.shape[0], 1))
            coords = torch.cat([coords, zeros], dim=1)
        elif self.poisson_disc_method == "3d":
            coords = poisson_disk_neighbors_3d(
                self.min_distance,
                n_points=self.n_points,
                box=(self.max_distance_z, self.max_distance_xy, self.max_distance_xy),
                seed=self.seed,
            )
            if self.ice_profile is not None:
                # Reject anything that would poke out of its OWN column's slab.
                # `max_distance_z` spans the whole profile, so without this the
                # thin regions get particles sitting in vacuum.
                z_bot, z_top = self.ice_profile.surfaces_at(
                    coords[:, :2], self.nxy_out, self.dx
                )
                fits = (coords[:, 2] - self.particle_radius >= z_bot) & (
                    coords[:, 2] + self.particle_radius <= z_top
                )
                coords, z_bot, z_top = coords[fits], z_bot[fits], z_top[fits]
                if self.water_air_interface:
                    coords, self.z_distribution = filter_by_local_z_density(
                        coords,
                        z_bot,
                        z_top,
                        sigma_frac=self.sigma_frac,
                        peak_amplitude=self.peak_amplitude,
                        baseline=self.baseline,
                    )
            elif self.water_air_interface:
                coords, self.z_distribution = filter_by_z_density(
                    coords,
                    self.max_distance_z,
                    sigma_frac=self.sigma_frac,
                    peak_amplitude=self.peak_amplitude,
                    baseline=self.baseline,
                )
        else:
            raise ValueError(
                f"Unknown method '{self.poisson_disc_method}'. Choose '2d' or '3d'."
            )
        self.coords = coords

    def _generate_coordinates_shape(self) -> None:
        """
        Generate coordinates (and orientations) via shape-aware RSA.

        Colliding the real rotated molecular footprint against a running
        occupancy grid instead of `min_distance`-apart bounding spheres --
        see `packing_backend`'s own docstring for why this reaches
        substantially higher density. A single species, duplicated: the
        candidate pool is one uniform `species_idx` (this class places one
        template, unlike `TomogramSpecimenGenerator`'s multi-species case).

        The accepted rotations are stored on `self._shape_rotations` for
        `generate_affine_matrices` to reuse directly -- they are the
        orientations the packer actually tested for collisions, so
        redrawing them at render time would render geometry that does not
        match what was packed (see that method's own comment).

        Under an `ice_profile`, the outside-ice region is pre-seeded into
        `pack_shapes_3d`'s own `occupancy` grid (the same hook obstacles
        like membranes use), rather than filtering accepted coordinates
        afterward: pre-seeding makes a candidate that lands in vacuum a
        rejected *attempt*, which RSA retries within its budget, instead of
        an accepted instance that just gets discarded -- so the attempt
        budget converges on placements that actually land, rather than
        being spent partly on ones that don't.
        """
        from .specimen.packing import build_species_mask, pack_shapes_3d

        grid_shape = (self.nz_out, self.nxy_out, self.nxy_out)
        if self.atom_coordinates is None:
            raise ValueError(
                "packing_backend='shape' needs atom_coordinates (the template's "
                "real atomic coordinates) to build its collision footprint."
            )
        mask = build_species_mask(self.atom_coordinates, self.dx, gap=self.gap)

        occupancy = None
        if self.ice_profile is not None:
            z_bot_field, z_top_field = self.ice_profile.surfaces(self.nxy_out, self.dx)
            # Packing voxel k is canvas voxel k, at (k - n // 2) * dx: the
            # position `pack_shapes_3d` records for it, and the one the
            # profile's own grid and window use.
            z_axis = (
                torch.arange(self.nz_out, dtype=torch.float32) - self.nz_out // 2
            ) * self.dx
            interior = (z_axis[:, None, None] >= z_bot_field[None]) & (
                z_axis[:, None, None] <= z_top_field[None]
            )
            occupancy = ~interior

        n_candidates = self.n_candidates
        if n_candidates is None:
            grid_volume = self.nz_out * self.nxy_out * self.nxy_out
            mask_volume = max(int(mask.sum().item()), 1)
            n_candidates = int(min(max(20 * grid_volume / mask_volume, 500), 200_000))
        species_idx = torch.zeros(n_candidates, dtype=torch.long)

        coords, rotation_matrices, _accepted_idx, _occupancy = pack_shapes_3d(
            [mask],
            species_idx,
            grid_shape,
            self.dx,
            occupancy=occupancy,
            n_orientations=self.n_orientations,
            max_retries=self.packing_max_retries,
            stall_patience=self.packing_stall_patience,
            seed=self.packing_seed,
            device=str(self.device),
            species_orientations=(
                None if self.orientations is None else [self.orientations]
            ),
        )

        if self.ice_profile is not None:
            z_bot, z_top = self.ice_profile.surfaces_at(
                coords[:, :2], self.nxy_out, self.dx
            )
        elif self.water_air_interface:
            ones = torch.ones(len(coords))
            z_bot = -self.max_distance_z / 2 * ones
            z_top = self.max_distance_z / 2 * ones

        if self.water_air_interface and len(coords) > 0:
            # Thin the jammed pack toward the local surfaces rather than
            # biasing where candidates are drawn from: RSA already
            # saturates density everywhere it's allowed to land, so nothing
            # is gained by restricting placement itself. Reusing the same
            # two-Gaussian keep-probability as `filter_by_local_z_density`
            # here has a much bigger accepted pool to thin than
            # poisson_disk's own raw candidates -- that's what makes the
            # bias actually show up (see that function's docstring for why
            # it can't, on a sparse pool).
            probs = _local_z_density_probs(
                coords[:, 2],
                z_bot,
                z_top,
                self.sigma_frac,
                self.peak_amplitude,
                self.baseline,
            )
            keep = torch.rand(len(coords)) < probs
            coords, rotation_matrices = coords[keep], rotation_matrices[keep]

        self.coords = coords
        self._shape_rotations = rotation_matrices

    def generate_affine_matrices(self) -> None:
        """
        Generate rotation matrices and corresponding affine matrices for
        each duplicate volume.

        For ``packing_backend='shape'``, reuses the orientations
        `_generate_coordinates_shape` already committed to during
        collision testing rather than drawing fresh ones -- redrawing
        would render a volume whose geometry doesn't match what the
        packer actually tested for overlaps (see
        `TomogramSpecimenGenerator._render_species_pool`'s identical
        comment). For ``'poisson_disk'``, orientation has no bearing on
        the (spherical) collision test, so rotations are drawn randomly
        here.

        Rotations are stored in `self.theta`.
        """
        self.N = len(self.coords)
        if self.packing_backend == "shape":
            R = self._shape_rotations
        elif self.orientations is not None:
            R = roma.unitquat_to_rotmat(
                rotations.resample_viewing_directions(self.orientations, self.N)
            )
        else:
            R = rotations.random_rotation_matrix(self.N)
        # in case only one position was found, ensures R is (1,3,3)
        if len(R.shape) == 2:
            R = R.unsqueeze(0)
        self.theta = rotations.build_affine_matrix(R)

    def _rotation_template(self) -> torch.Tensor:
        """
        `V` cropped to the part a rotation can move, see
        :func:`rotation_safe_crop`.

        Cached, since one template is rotated once per duplicate and the
        whole stack shares it. The key is the buffer's identity, so a `V`
        that is replaced or moved to another device re-crops.
        """
        key = (self.V.data_ptr(), tuple(self.V.shape), self.V.dtype)
        cached = getattr(self, "_rotation_template_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, rotation_safe_crop(self.V))
            self._rotation_template_cache = cached
        return cached[1]

    def placements(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """
        Draw the duplicates' positions and orientations, as :meth:`forward` does.

        Returns
        -------
        tuple of torch.Tensor, or None
            The template the copies are rotated from
            (:meth:`_rotation_template`), their affines with the sub-voxel
            part of each position folded in, ``(N, 3, 4)``, and their
            positions rounded to whole voxels, ``(N, 3)`` in Angstrom (see
            :func:`~specter.rotations.fold_subvoxel_offsets`); None when no
            position was drawn.
        """
        self.generate_coordinates()
        self.generate_affine_matrices()
        if len(self.coords) == 0:
            return None
        # Each duplicate is stamped at a whole voxel and the sub-voxel rest of
        # its position rides on the rotation's own resample. Folded once for
        # all N, so the chunk loop gains no per-chunk host transfer.
        template = self._rotation_template()
        theta, whole = fold_subvoxel_offsets(
            self.theta.to(template.device), self.coords, self.dx, template.shape
        )
        return template, theta, whole

    def stamp_rows(
        self,
        into: torch.Tensor,
        z_start: int,
        placed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """
        Add the duplicates' share of slices ``z_start`` onwards to `into`.

        `into` holds slices ``z_start`` to ``z_start + len(into)`` of the
        ``(nz_out, nxy_out, nxy_out)`` canvas :meth:`forward` stamps; each
        copy is rotated over the rows that land there only. Every voxel
        receives the values and additions :meth:`forward` gives it, in the
        same order, so the slabs of a canvas stamped this way make up the
        canvas :meth:`forward` returns, bit for bit.

        Parameters
        ----------
        into : torch.Tensor
            ``(Z, nxy_out, nxy_out)`` slab, modified in place.
        z_start : int
            Its first slice in the canvas.
        placed : tuple or None
            :meth:`placements`.

        Returns
        -------
        torch.Tensor
            `into`.
        """
        if placed is None:
            return into
        template, theta, whole = placed
        canvas = (self.nz_out, self.nxy_out, self.nxy_out)
        z_end = z_start + into.shape[0]
        centres, terms = self._stamp_plan(placed)
        for i, (px, py, pz) in enumerate(centres):
            bounds = clip_insert_bounds(
                (canvas[0] // 2 + pz, canvas[1] // 2 + py, canvas[2] // 2 + px),
                tuple(template.shape),
                canvas,
            )
            if bounds is None:
                continue
            dst, src = bounds
            lo, hi = max(dst[0].start, z_start), min(dst[0].stop, z_end)
            if lo >= hi:
                continue
            rows = slice(
                src[0].start + lo - dst[0].start, src[0].start + hi - dst[0].start
            )
            add_rotated_rows_(
                into[lo - z_start : hi - z_start, dst[1], dst[2]],
                template,
                theta[i : i + 1],
                rows,
                src[1],
                src[2],
                terms=None if terms is None else terms[i],
            )
        return into

    def _stamp_plan(
        self, placed: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[list[list[int]], list[Any] | None]:
        """
        Each copy's whole-voxel centre and its grid terms, once per placement.

        :meth:`stamp_rows` is called for every segment of a column and every
        field stamped there; the centres would otherwise cost a host
        synchronisation, and the terms a dozen small launches, each time.
        Held against a weak reference to the placement's affines (a tensor
        compares elementwise, so it cannot key a dictionary itself), and
        dropped once they are.
        """
        template, theta, whole = placed
        plans: dict[int, Any] = self.__dict__.setdefault("_stamp_plans", {})
        entry = plans.get(id(theta))
        plan = entry[1] if entry is not None and entry[0]() is theta else None
        if plan is None:
            # As insert_particles_into_micrograph places them.
            centres = (
                (whole.to(template.device) / self.dx).round().long().cpu().tolist()
            )
            terms = None
            if template.is_cuda:
                shape = tuple(template.shape)
                terms = [
                    rotated_rows_terms(shape, theta[i : i + 1])  # type: ignore[arg-type]
                    for i in range(len(centres))
                ]
            plan = (centres, terms)
            for key in [k for k, (ref, _) in plans.items() if ref() is None]:
                del plans[key]
            plans[id(theta)] = (weakref.ref(theta), plan)
        return plan

    def __getstate__(self) -> dict[str, Any]:
        # The stamp plans hold weak references, which do not pickle.
        state = dict(super().__getstate__())
        state.pop("_stamp_plans", None)
        return state

    def forward(self, into: torch.Tensor | None = None) -> torch.Tensor:
        """
        Full pipeline: generate coordinates, random rotations, rotate volumes,
        and insert them into a micrograph.

        Parameters
        ----------
        into : torch.Tensor, optional
            An existing ``(nz_out, nxy_out, nxy_out)`` canvas to accumulate the
            duplicates into, in place. When given, no separate accumulator is
            allocated and the duplicates are stamped straight onto it, which
            is what a caller that would otherwise do ``V += crowd()`` wants:
            at a 512-pixel box with ``pad_fft`` the accumulator is a second
            2 GB canvas held only to be added once. The rotated chunks follow
            ``into``'s device, so ``move_to_cpu`` has no effect on this path.

        Returns
        -------
        torch.Tensor
            The micrograph containing all duplicates, shape (nz_out, nxy_out,
            nxy_out) -- ``into`` itself when given. All-zeros (or ``into``
            unchanged) if no candidate positions were generated.
        """
        return self.stamp(self.placements(), into)

    def stamp(
        self,
        placed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        into: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Rotate the copies of :meth:`placements` and insert them, as :meth:`forward`.

        Parameters
        ----------
        placed : tuple or None
            :meth:`placements`.
        into : torch.Tensor, optional
            As for :meth:`forward`.

        Returns
        -------
        torch.Tensor
            As for :meth:`forward`.
        """
        if placed is None:
            if into is not None:
                return into
            return torch.zeros(
                self.nz_out, self.nxy_out, self.nxy_out, device=self.device
            )
        # Rotate and insert a chunk at a time, so neither the sampling grid nor
        # the stack of rotated duplicates is ever held for all N at once. The
        # accumulator follows `move_to_cpu`, matching where the rotated volumes
        # are sent -- at micrograph scale it is far larger than any chunk (a
        # 500 x 4096 x 4096 canvas is 33 GB) and is what `move_to_cpu` exists
        # to keep off the device.
        if into is not None:
            accumulator_device = into.device
            micrograph = into
        else:
            accumulator_device = (
                torch.device("cpu") if self.move_to_cpu else self.device
            )
            micrograph = torch.zeros(
                self.nz_out, self.nxy_out, self.nxy_out, device=accumulator_device
            )
        template, theta, whole = placed
        # The rotated chunks cross to the accumulator's device through one
        # reused buffer: `.to()` lands each in a fresh host allocation, and
        # faulting in its pages cost several times the copy (6 of a 4096-pixel
        # micrograph's 10 s of crowding). Same values either way.
        staging: torch.Tensor | None = None
        for start in track(
            range(0, len(whole), self.chunk_size),
            description="Rotating duplicates and insert into micrograph",
            transient=True,
            disable=not self.progressbars,
        ):
            end = min(start + self.chunk_size, len(whole))
            volumes = rotations.rotate_volume(
                template,
                theta[start:end],
                padding_mode="zeros",
            )
            if volumes.device != accumulator_device:
                if staging is None or staging.shape[0] < volumes.shape[0]:
                    staging = torch.empty(
                        volumes.shape, dtype=volumes.dtype, device=accumulator_device
                    )
                volumes = staging[: volumes.shape[0]].copy_(volumes)
            micrograph = insert_particles_into_micrograph(
                volumes,
                whole[start:end],
                pixel_size=self.dx,
                micrograph=micrograph,
            )
        return micrograph


class MixedCrowd:
    """
    A crowd whose copies are of several structures, in given proportions.

    Positions and orientations are drawn as a single-structure crowd draws
    them, and only then the structure of each copy, so under one seed the
    copies lie where `CrowdWithDuplicates` puts them, whatever the mixture.
    It takes that class's place in `specter.imaging`: the same
    :meth:`placements`, :meth:`stamp_rows` and call.

    Parameters
    ----------
    crowds : sequence of CrowdWithDuplicates
        One per structure, alike in everything but their templates. The
        first draws the placements.
    weights : sequence of float
        How common each structure is among the copies; need not sum to 1.
    """

    def __init__(
        self, crowds: Sequence[CrowdWithDuplicates], weights: Sequence[float]
    ) -> None:
        if len(crowds) != len(weights) or not crowds:
            raise ValueError(f"{len(crowds)} crowds for {len(weights)} weights")
        self.crowds = list(crowds)
        self.weights = torch.as_tensor(list(weights), dtype=torch.float64)
        if bool((self.weights < 0).any()) or not float(self.weights.sum()) > 0:
            raise ValueError("weights must be non-negative, and not all zero")

    @property
    def packing_seed(self) -> int | None:
        """The first crowd's, which draws for them all."""
        return self.crowds[0].packing_seed

    @packing_seed.setter
    def packing_seed(self, seed: int | None) -> None:
        self.crowds[0].packing_seed = seed

    def placements(
        self,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] | None:
        """
        Draw the copies, and share them out among the structures.

        Returns
        -------
        list, or None
            :meth:`CrowdWithDuplicates.placements` for each structure's own
            copies, None for a structure that got none; None when no position
            was drawn.
        """
        lead = self.crowds[0]
        lead.generate_coordinates()
        lead.generate_affine_matrices()
        if len(lead.coords) == 0:
            return None
        kind = torch.multinomial(self.weights, len(lead.coords), replacement=True)
        placed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        for k, crowd in enumerate(self.crowds):
            mine = kind == k
            if not bool(mine.any()):
                placed.append(None)
                continue
            template = crowd._rotation_template()
            theta, whole = fold_subvoxel_offsets(
                lead.theta[mine.to(lead.theta.device)].to(template.device),
                lead.coords[mine.to(lead.coords.device)],
                lead.dx,
                template.shape,
            )
            placed.append((template, theta, whole))
        return placed

    def stamp_rows(
        self,
        into: torch.Tensor,
        z_start: int,
        placed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] | None,
    ) -> torch.Tensor:
        """`CrowdWithDuplicates.stamp_rows`, one structure after another."""
        for crowd, own in zip(self.crowds, placed or [], strict=False):
            crowd.stamp_rows(into, z_start, own)
        return into

    def __call__(self, into: torch.Tensor) -> torch.Tensor:
        """Draw the copies and add them to the canvas `into`, in place."""
        for crowd, own in zip(self.crowds, self.placements() or [], strict=False):
            crowd.stamp(own, into)
        return into
