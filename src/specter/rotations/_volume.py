"""
Rotating volumes: real-space affine resampling, Fourier-space rotation and
translation, and the affine-matrix helpers they share.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..fft import fft3, ifft3


def affine_sampling_grid(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    align_corners: bool = False,
    z_rows: slice | None = None,
) -> torch.Tensor:
    """
    Sampling grid for ``grid_sample``, equal to
    ``F.affine_grid(theta, [B, 1, nz, ny, nx], align_corners)``.

    Parameters
    ----------
    theta : torch.Tensor
        Affine matrices, shape (B, 3, 4), mapping output (x, y, z) in
        normalized coordinates to input coordinates.
    nz, ny, nx : int
        Output volume dimensions.
    align_corners : bool, optional
        As for ``affine_grid``. Default False.
    z_rows : slice, optional
        Only these output z rows; the grid is elementwise in z, so they are
        the whole grid's rows bit for bit.

    Returns
    -------
    torch.Tensor
        Shape (B, nz, ny, nx, 3), last axis (x, y, z).

    Notes
    -----
    ``affine_grid`` materialises the identity grid, stacks a ones column
    onto it and runs a ``bmm`` over every voxel: at 512^3 that is 43 ms and
    ~1.5 GB of temporaries for a grid whose ``grid_sample`` then costs 7 ms.
    The grid is affine in three 1-D coordinate vectors, so it is built here
    as a sum of three broadcast outer products and written exactly once
    (2.9 ms at 512^3, no temporaries). Values agree with ``affine_grid`` to
    float rounding (4e-7 in normalized units at 512^3, and 7e-16 against a
    float64 reference; ``affine_grid`` itself sits at 9e-8 from that
    reference).
    """
    gx, gy, gz = affine_grid_terms(theta, nz, ny, nx, align_corners, z_rows)
    return (gx + gy) + gz


def affine_grid_terms(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    align_corners: bool = False,
    z_rows: slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The three terms :func:`affine_sampling_grid` sums, ``(gx + gy) + gz``.

    Shapes (B, 1, 1, nx, 3), (B, 1, ny, 1, 3) and (B, Z, 1, 1, 3), the
    translation carried by the z term. Exposed so a kernel that forms the
    grid on the fly (:func:`~specter.rotations._stamp.add_rotated_rows_`)
    sums the same values in the same order.
    """
    B = theta.shape[0]
    device, dtype = theta.device, theta.dtype

    def axis(n: int) -> torch.Tensor:
        if align_corners:
            return torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)
        return (torch.arange(n, device=device, dtype=dtype) * 2.0 + 1.0) / n - 1.0

    A = theta[:, :, :3]  # out = A @ (x, y, z) + b
    b = theta[:, :, 3]
    x, y, z = axis(nx), axis(ny), axis(nz)
    if z_rows is not None:
        # Elementwise in z, so a range of rows is the whole grid's rows to
        # the last bit.
        z = z[z_rows]
    gx = x.view(1, 1, 1, nx, 1) * A[:, :, 0].view(B, 1, 1, 1, 3)
    gy = y.view(1, 1, ny, 1, 1) * A[:, :, 1].view(B, 1, 1, 1, 3)
    gz = z.view(1, -1, 1, 1, 1) * A[:, :, 2].view(B, 1, 1, 1, 3) + b.view(B, 1, 1, 1, 3)
    return gx, gy, gz


def _isotropic_half_widths(
    nz: int,
    ny: int,
    nx: int,
    align_corners: bool,
    domain: Literal["real", "fourier"] = "real",
) -> list[float]:
    """
    Per-axis factors converting normalised coordinates to isotropic units.

    Parameters
    ----------
    nz, ny, nx : int
        Volume dimensions.
    align_corners : bool
        The ``grid_sample`` convention the grid is read under.
    domain : {"real", "fourier"}, optional
        "real" for a volume of voxels, "fourier" for an fftshifted spectrum of
        one. Default "real".

    Returns
    -------
    list of float
        One factor per axis, in (x, y, z) order.

    Notes
    -----
    A rotation is isotropic in voxels, so it is conjugated by these factors.
    In real space the factor is an axis's half-width in voxels: ``n / 2``
    under ``align_corners=False``, where the normalised range [-1, 1] spans
    the outer voxel edges, and ``(n - 1) / 2`` under ``align_corners=True``,
    where it spans the outer voxel centres. In Fourier space the isotropic
    unit is the frequency, and index ``j`` of an axis of length ``n`` is the
    frequency ``j / n``: one normalised unit is ``1 / 2`` cycle per voxel on
    every axis under ``align_corners=False`` (a common factor, set to 1), and
    ``(n - 1) / (2 n)`` under ``align_corners=True``. Only the ratios between
    axes matter. A cube never reaches this function: its callers keep the
    original ``(n - 1) / 2`` arithmetic, which is exact there because the
    common factor cancels, and changing it would change float rounding.
    """
    dims = (nx, ny, nz)
    if domain == "fourier":
        if align_corners:
            return [(n - 1) / n for n in dims]
        return [1.0, 1.0, 1.0]
    if align_corners:
        return [(n - 1) / 2 for n in dims]
    return [n / 2 for n in dims]


def _relion_rotation_grid(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    align_corners: bool,
    domain: Literal["real", "fourier"] = "real",
    z_rows: slice | None = None,
) -> torch.Tensor:
    """
    Build a sampling grid for RELION-convention rotation about [nz//2, ny//2, nx//2].

    ``affine_sampling_grid`` of :func:`_relion_affine`'s composed affine.
    """
    composed = _relion_affine(theta, nz, ny, nx, align_corners, domain)
    return affine_sampling_grid(composed, nz, ny, nx, align_corners, z_rows)


def _relion_affine(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    align_corners: bool,
    domain: Literal["real", "fourier"] = "real",
) -> torch.Tensor:
    """
    The affine :func:`affine_sampling_grid` takes for a RELION-convention
    rotation about [nz//2, ny//2, nx//2].

    Parameters
    ----------
    theta : torch.Tensor
        Batch of affine matrices, Bx3x4.
    nz, ny, nx : int
        Volume dimensions.
    align_corners : bool
        Passed to affine_grid.
    domain : {"real", "fourier"}, optional
        What the volume holds, which sets the per-axis scale of a non-cubic
        box (see :func:`_isotropic_half_widths`). Default "real".

    Returns
    -------
    composed : torch.Tensor
        Shape (B, 3, 4), mapping output to input normalised coordinates.

    Notes
    -----
    Composed into a single ``affine_grid`` call rather than built as an identity
    grid that is then centred, scaled, rotated, unscaled, uncentred and
    translated in six separate elementwise passes. Every one of those passes
    materialises another ``(B, nz, ny, nx, 3)`` tensor -- 201 MB per batch
    element for a 256^3 volume -- which made the grid, not the ``grid_sample``
    it feeds, the dominant cost of :func:`rotate_volume`.

    The chain is affine in the identity grid ``g``, so it collapses exactly::

        ((g - c) * s) @ R.T / s + c + dx  ==  g @ A + b

    with ``A = diag(s) R.T diag(1/s)`` and ``b = c + dx - c @ A``, and
    ``affine_grid(M)`` itself evaluates ``g @ M[:, :3].T + M[:, 3]``. Measured
    1.8x faster at 1.7x lower peak memory on a 256^3 volume, and identical to
    the six-pass form to 2e-16 in float64.

    ``c`` is the identity grid's value at ``[nz//2, ny//2, nx//2]``, the RELION
    origin, written in closed form here (in ``affine_grid``'s (x, y, z) output
    order) instead of read back out of a materialised grid.
    """
    device, dtype = theta.device, theta.dtype

    # scale (to make the coordinates isotropic) and the RELION centre in
    # normalized (x, y, z) coordinates, built in ONE host-to-device transfer.
    # A small volume's rotation is launch-bound rather than bandwidth-bound --
    # a 32^3 grid_sample is ~0.35 ms of pure overhead either way -- so a second
    # `torch.tensor([...])` here, cheap as it looks, measured as a 4-5%
    # regression on the sub-64^3 volumes `packing/_shape.py` rotates in bulk.
    if align_corners:
        center_xyz = [
            2.0 * (nx // 2) / (nx - 1) - 1.0,
            2.0 * (ny // 2) / (ny - 1) - 1.0,
            2.0 * (nz // 2) / (nz - 1) - 1.0,
        ]
    else:
        center_xyz = [
            (2.0 * (nx // 2) + 1.0) / nx - 1.0,
            (2.0 * (ny // 2) + 1.0) / ny - 1.0,
            (2.0 * (nz // 2) + 1.0) / nz - 1.0,
        ]
    if nx == ny == nz:
        # The common factor cancels on a cube; this arithmetic is kept as it
        # was so a cubic grid is unchanged to the last bit.
        half_widths = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2]
    else:
        half_widths = _isotropic_half_widths(nz, ny, nx, align_corners, domain)
    consts = torch.tensor(
        half_widths + center_xyz,
        device=device,
        dtype=dtype,
    )
    scale, center = consts[:3], consts[3:]

    # A = diag(scale) @ R.T @ diag(1/scale)
    A = (
        scale.view(1, 3, 1)
        * theta[..., :-1].transpose(1, 2)
        * (1.0 / scale).view(1, 1, 3)
    )
    center = center.view(1, 1, 3).expand(theta.size(0), 1, 3)

    # translate the grid
    offset = center.squeeze(1) + theta[..., -1] - center.bmm(A).squeeze(1)
    return torch.cat([A.transpose(1, 2), offset.unsqueeze(-1)], dim=-1)


def _translation_per_axis(
    t: torch.Tensor, nz: int, ny: int, nx: int, align_corners: bool = False
) -> torch.Tensor:
    """
    Re-express a translation on each axis's own normalised scale.

    `translations_angstrom_to_torch` normalises every component by the
    volume's x width, and `build_affine_matrix` pre-rotates the in-plane
    shift into the volume frame, which gives it a y and z component too.
    ``grid_sample`` reads each component in units of that axis's own
    half-width, so each component is rescaled from the x-normalised scale
    (``nx / 2`` voxels per unit) to its own axis's half-width, which restores
    a lab-frame shift of ``-t`` at any rotation. The half-width is ``n / 2``
    under ``align_corners=False`` and ``(n - 1) / 2`` under
    ``align_corners=True`` (see :func:`_isotropic_half_widths`), so under the
    latter even the x component, and a cube's, is rescaled. A cube under
    ``align_corners=False`` is returned unchanged, bit for bit.

    Parameters
    ----------
    t : torch.Tensor
        Translations in x-normalised units, shape (B, 3), (x, y, z) order.
    nz, ny, nx : int
        Volume dimensions.
    align_corners : bool, optional
        The ``grid_sample`` convention the translation is read under.
        Default False.

    Returns
    -------
    torch.Tensor
        Translations on each axis's own normalised scale, shape (B, 3).
    """
    if nx == ny == nz and not align_corners:
        return t
    hx, hy, hz = _isotropic_half_widths(nz, ny, nx, align_corners)
    unit = nx / 2  # voxels per x-normalised unit, translations_angstrom_to_torch
    f = t.new_tensor([unit / hx, unit / hy, unit / hz])
    return t * f


def rotation_sampling_grid(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    origin: Literal["relion", "center"] = "relion",
    align_corners: bool = False,
    domain: Literal["real", "fourier"] = "real",
    z_rows: slice | None = None,
) -> torch.Tensor:
    """
    Sampling grid for an isotropic rotation and translation of a (Z, Y, X) volume.

    The one grid construction behind both :func:`rotate_volume` and
    :class:`~specter.rotations.VolumeRotator`, so the two cannot drift apart.

    Parameters
    ----------
    theta : torch.Tensor
        Batch of affine matrices, shape (B, 3, 4), as built by
        :func:`build_affine_matrix`; the translation column is in the
        x-normalised units of :func:`translations_angstrom_to_torch`.
    nz, ny, nx : int
        Volume dimensions.
    origin : str, optional
        "relion" rotates about ``[nz//2, ny//2, nx//2]``, "center" about
        ``[(nz - 1) / 2, (ny - 1) / 2, (nx - 1) / 2]``. Default "relion".
    align_corners : bool, optional
        As for ``grid_sample``. Default False.
    domain : {"real", "fourier"}, optional
        "real" rotates a volume of voxels; "fourier" rotates an fftshifted
        spectrum, whose isotropic unit is the frequency rather than the voxel
        (see :func:`_isotropic_half_widths`). They differ only on a non-cubic
        box. A "fourier" grid is meant for a translation-free `theta`, since a
        spectrum is displaced by a phase ramp instead. Default "real".

    z_rows : slice, optional
        Only these output z rows, bit for bit the whole grid's rows.

    Returns
    -------
    torch.Tensor
        Sampling grid, shape (B, nz, ny, nx, 3), last axis (x, y, z); ``nz``
        is the number of `z_rows` when given.

    Notes
    -----
    Normalised coordinates scale differently per axis on a non-cubic box, so
    the rotation is conjugated by the per-axis half-widths (a rotation must
    preserve distances in voxels) and the translation is re-expressed on each
    axis's scale (:func:`_translation_per_axis`). On a cube both are
    identities under ``align_corners=False`` and are skipped, so a cubic grid
    is exactly ``affine_sampling_grid(theta)`` for "center" and
    ``_relion_rotation_grid(theta)`` for "relion". Under
    ``align_corners=True`` a cube's translation is still rescaled, since the
    x-normalised units of :func:`translations_angstrom_to_torch` assume the
    ``n / 2`` half-width.
    """
    composed = rotation_affine(theta, nz, ny, nx, origin, align_corners, domain)
    return affine_sampling_grid(composed, nz, ny, nx, align_corners, z_rows)


def rotation_affine(
    theta: torch.Tensor,
    nz: int,
    ny: int,
    nx: int,
    origin: Literal["relion", "center"] = "relion",
    align_corners: bool = False,
    domain: Literal["real", "fourier"] = "real",
) -> torch.Tensor:
    """
    The affine :func:`rotation_sampling_grid` hands :func:`affine_sampling_grid`.

    Parameters
    ----------
    theta, nz, ny, nx, origin, align_corners, domain
        As for :func:`rotation_sampling_grid`.

    Returns
    -------
    torch.Tensor
        Shape (B, 3, 4), mapping output to input normalised coordinates, so
        that ``affine_sampling_grid(rotation_affine(theta, ...), ...)`` is
        ``rotation_sampling_grid(theta, ...)``.
    """
    cubic = nx == ny == nz
    if not cubic or align_corners:
        t = _translation_per_axis(theta[..., 3], nz, ny, nx, align_corners)
        theta = torch.cat([theta[..., :3], t.unsqueeze(-1)], dim=-1)
    if origin == "relion":
        return _relion_affine(theta, nz, ny, nx, align_corners, domain)
    if cubic:
        return theta
    # PyTorch centre: ((g * s) @ R.T) / s + t  ==  g @ A + t
    t = theta[..., 3]
    scale = torch.tensor(
        _isotropic_half_widths(nz, ny, nx, align_corners, domain),
        device=theta.device,
        dtype=theta.dtype,
    )
    R = theta[..., :3]
    A = scale.view(1, 3, 1) * R.transpose(1, 2) * (1.0 / scale).view(1, 1, 3)
    return torch.cat([A.transpose(1, 2), t.unsqueeze(-1)], dim=-1)


def rotate_volume(
    V: torch.Tensor,
    theta: torch.Tensor,
    origin: Literal["relion", "center"] = "relion",
    padding_mode: Literal["zeros", "border", "reflection"] = "border",
    align_corners: bool = False,
    domain: Literal["real", "fourier"] = "real",
    z_rows: slice | None = None,
) -> torch.Tensor:
    """
    Rotates a single 3D volume based on the batch of 3x4 affine transform matrices.

    Written by Tristan Bepler.

    Parameters
    ----------
    V : torch.Tensor
        The volume to be rotated, must be real-valued. Shape (Z, Y, X).
    theta : torch.Tensor
        Batch of affine matrices, Bx3x4.
        Concatenates a 3x3 rotation matrix and a 3x1 translation vector, the
        latter in the x-normalised units of :func:`translations_angstrom_to_torch`
        (see :func:`build_affine_matrix`). The rotation is isotropic in voxels
        for a non-cubic volume under either `origin`; the grid is built by
        :func:`rotation_sampling_grid`, the same construction
        :class:`~specter.rotations.VolumeRotator` uses.
    origin : str, optional
        Convention for the index of the origin of rotation. "relion" defines the
        origin to be at [nz//2, ny//2, nx//2], whereas "center" sets it to the
        grid's geometric centre, [(nz - 1) / 2, (ny - 1) / 2, (nx - 1) / 2]. The
        two differ by half a voxel per axis for even-sized volumes and coincide
        for odd-sized ones. Default "relion".
    padding_mode : str, optional
        Padding mode for grid_sample. Default "border".
    align_corners : bool, optional
        As for ``grid_sample``. Default False.
    domain : {"real", "fourier"}, optional
        "fourier" when `V` is one part of an fftshifted spectrum, as
        :func:`rotate_volume_fourier` passes it; see
        :func:`rotation_sampling_grid`. Default "real".
    z_rows : slice, optional
        Only these z rows of the output, bit for bit the rows of the whole
        rotation (the grid is elementwise and ``grid_sample`` per voxel), at
        their share of its cost.

    Returns
    -------
    V_rotated : torch.Tensor
         The rotated volumes. Shape (B, Z, Y, X), ``Z`` the number of
         `z_rows` when given.
    """

    B = theta.size(0)
    nz, ny, nx = V.size()

    def sample(vol: torch.Tensor, theta_b: torch.Tensor) -> torch.Tensor:
        grid = rotation_sampling_grid(
            theta_b, nz, ny, nx, origin, align_corners, domain, z_rows
        )
        vin = vol[None, None].expand(theta_b.shape[0], 1, nz, ny, nx)
        return F.grid_sample(
            vin, grid, align_corners=align_corners, padding_mode=padding_mode
        )[:, 0]

    if torch.is_grad_enabled() and V.requires_grad:
        # Training (a reconstruction): the sampling grid is three floats per
        # voxel per image, 1.6 GB at a 512 box, and grid_sample's backward
        # needs it, so a batch of three kept 4.8 GB of grids alive from the
        # forward to the backward. Recomputing each image's grid in the
        # backward instead (one broadcast write) and sampling one image at
        # a time took a reconstruction step's peak from 16 to 10 GiB for
        # ~5% more time. The values are the same: grid_sample is per-voxel,
        # so batching changes no arithmetic.
        return torch.cat(
            [
                checkpoint(sample, V, theta[b : b + 1], use_reentrant=False)
                for b in range(B)
            ],
            dim=0,
        )
    return sample(V, theta)  # B x Z x Y x X


def split_affine_translation(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Split an affine into a translation-free affine and its real-space displacement.

    A translation cannot be applied by resampling Fourier coefficients: shifting
    the samples of a spectrum modulates the density rather than moving it. Fourier
    rotation paths therefore strip the translation out, rotate, and reapply the
    displacement as a phase ramp (see :func:`apply_fourier_translation`).

    Parameters
    ----------
    theta : torch.Tensor
        Batch of affine matrices, shape (B, 3, 4), as built by
        :func:`build_affine_matrix`.

    Returns
    -------
    theta_rot : torch.Tensor
        The same affines with a zero translation column, shape (B, 3, 4).
    displacement : torch.Tensor
        Real-space displacement the translation column encodes, shape (B, 3), in
        normalized coordinates and (x, y, z) order.

    Notes
    -----
    ``rotate_volume`` samples the input at ``R x + T'``, which transforms the
    density by ``R^-1`` and then displaces it by ``-R^-1 T'``. The rotation part
    is assumed orthonormal, so ``R^-1`` is evaluated as ``R^T``.
    """
    R = theta[..., :3]
    T = theta[..., 3]
    theta_rot = torch.concat([R, torch.zeros_like(T).unsqueeze(-1)], dim=-1)
    displacement = -torch.einsum("bji,bj->bi", R, T)
    return theta_rot, displacement


def fourier_origin_displacement(
    theta: torch.Tensor, nz: int, ny: int, nx: int
) -> torch.Tensor:
    """
    Displacement converting a DC-centred rotation into one about the grid centre.

    A Fourier-space rotation is always centred on the spectrum's DC coefficient,
    which ``fft3(V, shift=True)`` places at index ``n // 2``: the ``origin="relion"``
    convention. Rotating about a different point ``c`` is the same rotation followed
    by a rigid displacement of ``(I - R^-1)(c - c0)``, so ``origin="center"`` costs
    one extra term in the phase ramp rather than a second resampling.

    Parameters
    ----------
    theta : torch.Tensor
        Batch of affine matrices, shape (B, 3, 4).
    nz, ny, nx : int
        Volume dimensions. Must be equal; see Raises.

    Returns
    -------
    displacement : torch.Tensor
        Displacement in normalized coordinates, shape (B, 3), (x, y, z) order,
        ready to be added to :func:`split_affine_translation`'s displacement.

    Raises
    ------
    ValueError
        If the volume is not cubic. The correction is computed in voxel units,
        since ``(I - R^-1)`` mixes axes and normalized coordinates scale
        differently per axis. A non-cubic box would also need `rotate_volume`'s
        anisotropic rescaling, which only its ``origin="relion"`` path performs.

    Notes
    -----
    ``origin="center"`` sits at ``(n - 1) / 2`` and ``origin="relion"`` at
    ``n // 2``, so the two differ by half a voxel per axis for even-sized volumes
    and coincide exactly for odd-sized ones, where this returns zero.
    """
    if not (nz == ny == nx):
        raise ValueError(
            "origin='center' is only supported for cubic volumes in Fourier space, "
            f"got (nz, ny, nx) = ({nz}, {ny}, {nx}). Use origin='relion', or rotate "
            "in real space."
        )

    R = theta[..., :3]
    offset = -0.5 if nz % 2 == 0 else 0.0
    delta = torch.full(
        (theta.shape[0], 3), offset, device=theta.device, dtype=theta.dtype
    )
    # (I - R^-1) delta, in voxels, then converted to normalized coordinates.
    displacement_voxels = delta - torch.einsum("bji,bj->bi", R, delta)
    return displacement_voxels * 2.0 / nz


def apply_fourier_translation(
    V_f: torch.Tensor, displacement: torch.Tensor
) -> torch.Tensor:
    """
    Displace a volume by multiplying its spectrum with a phase ramp.

    Parameters
    ----------
    V_f : torch.Tensor
        Batch of fftshifted complex spectra, shape (B, Z, Y, X).
    displacement : torch.Tensor
        Displacement in normalized coordinates, shape (B, 3), (x, y, z) order, as
        returned by :func:`split_affine_translation`.

    Returns
    -------
    V_f_shifted : torch.Tensor
        Spectra multiplied by ``exp(-2*pi*i*f.d)``, shape (B, Z, Y, X).

    Notes
    -----
    A phase ramp is exact to floating-point precision, including for sub-voxel
    displacements, where the real-space path interpolates. It is also circular:
    density leaving one face reappears at the opposite one, whereas
    :func:`rotate_volume` pads according to `padding_mode`. The two agree wherever
    the density is compact and away from the box edges.
    """
    if not torch.any(displacement != 0):
        return V_f

    _, nz, ny, nx = V_f.shape
    real_dtype = V_f.real.dtype

    def ramp(n: int, d_norm: torch.Tensor) -> torch.Tensor:
        # Normalized coordinates span [-1, 1] across n samples, so one normalized
        # unit is n/2 voxels.
        d = d_norm.to(real_dtype) * n / 2
        f = torch.fft.fftshift(
            torch.fft.fftfreq(n, device=V_f.device, dtype=real_dtype)
        )
        return torch.exp(-2j * torch.pi * f[None, :] * d[:, None])

    return (
        V_f
        * ramp(nz, displacement[:, 2])[:, :, None, None]
        * ramp(ny, displacement[:, 1])[:, None, :, None]
        * ramp(nx, displacement[:, 0])[:, None, None, :]
    )


def rotate_volume_fourier(
    V: torch.Tensor,
    theta: torch.Tensor,
    origin: Literal["relion", "center"] = "relion",
    padding_mode: Literal["zeros", "border", "reflection"] = "border",
    align_corners: bool = False,
) -> torch.Tensor:
    """
    Rotate a 3D volume by interpolating in Fourier space.

    Transforms to Fourier space, rotates real and imaginary parts separately
    using :func:`rotate_volume`, then transforms back. Any translation carried by
    `theta` is applied as a phase ramp rather than by resampling, which would
    modulate the density instead of moving it.

    Parameters
    ----------
    V : torch.Tensor
        Volume to rotate, shape (Z, Y, X).
    theta : torch.Tensor
        Batch of affine matrices, shape (B, 3, 4).
    origin : str, optional
        Rotation origin convention ('relion' or 'center'). The spectrum is
        fftshifted, placing its DC term at ``n // 2``, so the rotation itself is
        always centred there; 'center' is reached by folding the half-voxel offset
        into the phase ramp (see :func:`fourier_origin_displacement`, which
        restricts it to cubic volumes). Default is 'relion'.
    padding_mode : str, optional
        Padding mode for grid sampling. Default is 'border'.
    align_corners : bool, optional
        Passed to affine_grid and grid_sample. Default is False.

    Returns
    -------
    V_rot : torch.Tensor
        Rotated volume, shape (B, Z, Y, X).
    """
    if origin not in ("relion", "center"):
        raise ValueError(f"Unknown origin: {origin}. Must be 'relion' or 'center'.")

    # Fourier domain
    V_f = fft3(V, shift=True)  # Z x X x Y

    theta_rot, displacement = split_affine_translation(theta)
    # The displacement is still in x-normalised units; the phase ramp reads
    # each component on its own axis's scale, as the real-space grid does.
    # The ramp's scale is n / 2 voxels per normalised unit whatever
    # `align_corners` is, hence the fixed convention here.
    nz, ny, nx = V.shape
    displacement = _translation_per_axis(displacement, nz, ny, nx, False)
    if origin == "center":
        displacement = displacement + fourier_origin_displacement(theta, *V.shape)

    # rotate real and imag parts
    V_f_rot_real = rotate_volume(
        V_f.real,
        theta_rot,
        origin="relion",
        padding_mode=padding_mode,
        align_corners=align_corners,
        domain="fourier",
    )
    V_f_rot_imag = rotate_volume(
        V_f.imag,
        theta_rot,
        origin="relion",
        padding_mode=padding_mode,
        align_corners=align_corners,
        domain="fourier",
    )
    V_f_rot = apply_fourier_translation(
        torch.complex(V_f_rot_real, V_f_rot_imag), displacement
    )
    V_rot = ifft3(V_f_rot, shift=True)
    return V_rot.real  # B x Z x X x Y


def translations_angstrom_to_torch(
    T: torch.Tensor, n: int, voxel_size: float
) -> torch.Tensor:
    """
    Builds a batch of normalized translation vectors from rlnOriginXAngst and rlnOriginYAngst.

    Torch affine matrix uses a normalized coordinate system, where the coordinates
    of each axis ranges from [-1, 1]. Therefore, we need to do a coordinate
    transformation to match this Torch coordinate system for translations.

    Parameters
    ----------
    T : torch.Tensor
        Translation vector of shape (N, 2), built from [rlnOriginXAngst, rlnOriginYAngst]. In Å.
    n : int
        Number of pixels in x/y direction.
    voxel_size : float
        Voxel size in Å.

    Returns
    -------
    T_norm : torch.Tensor
        Batch of Torch normalized translation vectors with shape (N, 3).
    """
    num = len(T)
    if T.shape[-1] == 2:
        tz = torch.zeros(num, device=T.device)
        T = torch.concat([T, tz[..., None]], dim=-1)
    T_norm = T * 2 / n / voxel_size
    return T_norm


def build_affine_matrix(R: torch.Tensor, T: torch.Tensor | None = None) -> torch.Tensor:
    """
    Build a batch of Torch affine matrices (N, 3, 4) from rotation matrices and translations.

    The translation vector is pre-rotated, T_i' = sum_j R_ij * T_j, so that the
    shift acts in the lab frame rather than in the particle's own frame.
    ``grid_sample`` samples the input at ``R x + T'``, which transforms the density
    by ``R^-1`` followed by ``-R^-1 T'``; setting ``T' = R T`` makes the net
    displacement ``-T`` for any rotation. This matches RELION/CryoSPARC's origin
    offsets, which are image-plane shifts applied after the projection direction is
    fixed. Passing ``T`` through unrotated would instead shift the particle before
    the rotation.

    Parameters
    ----------
    R : torch.Tensor
        Batch of rotation matrices, shape (N, 3, 3).
    T : torch.Tensor, optional
        Batch of Torch-normalized translation vectors, shape (N, 3).
        Must be normalized via :func:`translations_angstrom_to_torch` first.
        If None, zero translations are used.

    Returns
    -------
    theta : torch.Tensor
        Batch of affine matrices, shape (N, 3, 4).
    """
    if R.ndim == 2:
        R = R.unsqueeze(0)
    if T is not None and T.ndim == 1:
        T = T.unsqueeze(0)
    if T is None:
        T = R.new_zeros(R.shape[0], 3)

    Tprime = torch.zeros_like(T)
    Tprime[:, 0] = R[:, 0, 0] * T[:, 0] + R[:, 0, 1] * T[:, 1] + R[:, 0, 2] * T[:, 2]
    Tprime[:, 1] = R[:, 1, 0] * T[:, 0] + R[:, 1, 1] * T[:, 1] + R[:, 1, 2] * T[:, 2]
    Tprime[:, 2] = R[:, 2, 0] * T[:, 0] + R[:, 2, 1] * T[:, 1] + R[:, 2, 2] * T[:, 2]
    theta = torch.concat([R, Tprime.unsqueeze(2)], dim=-1)
    return theta


def fold_subvoxel_offsets(
    theta: torch.Tensor,
    positions: torch.Tensor,
    pixel_size: float,
    template_shape: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Move each copy's sub-voxel offset into the affine that resamples it.

    :func:`~specter.arrays.insert_particles_into_micrograph` stamps at whole voxels, so on its
    own a copy lands up to half a voxel from its recorded position on every
    axis. A rotated copy is resampled anyway, and a translation in the same
    affine costs nothing: this splits each position into the whole voxel the
    copy is stamped at and the remainder, which the rotation then applies.

    Parameters
    ----------
    theta : torch.Tensor
        Affine matrices from :func:`~specter.rotations.build_affine_matrix`,
        shape (N, 3, 4), applied to the template by
        :func:`~specter.rotations.rotate_volume` (``origin="relion"``).
    positions : torch.Tensor
        Copy centres (x, y, z) in physical units, origin at the canvas centre,
        shape (N, 3) or (N, 2) (z taken as zero).
    pixel_size : float
        Voxel size, in the units of `positions`.
    template_shape : sequence of int
        Shape (Z, Y, X) of the volume `theta` will be applied to; the
        translation is normalised by its x width.

    Returns
    -------
    theta : torch.Tensor
        The affines with the remainder added as a lab-frame displacement,
        shape (N, 3, 4).
    positions_whole : torch.Tensor
        Positions rounded to whole voxels, in physical units, shape (N, 3),
        to pass to :func:`~specter.arrays.insert_particles_into_micrograph`.

    Notes
    -----
    ``build_affine_matrix(R, T)`` displaces the density by ``-T`` in the lab
    frame whatever ``R`` is, by pre-rotating ``T``; the remainder ``f`` is
    therefore added as ``R @ (-f)`` in the normalised units of
    :func:`~specter.rotations.translations_angstrom_to_torch`, on top of any
    translation `theta` already carries. The rounding is the one
    :func:`~specter.arrays.insert_particles_into_micrograph` applies, so the two parts add
    back to the position exactly. Trilinear resampling conserves the first
    moment of a shifted density, so the copy's centroid lands on its position
    to interpolation accuracy rather than to the nearest voxel.
    """
    if positions.shape[1] == 2:
        positions = torch.cat([positions, positions.new_zeros(len(positions), 1)], 1)
    voxels = positions / pixel_size
    whole = voxels.round()
    remainder = (voxels - whole).to(device=theta.device, dtype=theta.dtype)
    shift = translations_angstrom_to_torch(-remainder, int(template_shape[-1]), 1.0)
    R = theta[..., :3]
    t = theta[..., 3] + torch.einsum("bij,bj->bi", R, shift)
    return torch.cat([R, t.unsqueeze(-1)], dim=-1), whole * pixel_size
