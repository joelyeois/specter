"""
`add_rotated_rows_`: add some rows of a rotated volume into a canvas, with
the sampling grid formed on the fly.

A crowd's copies are stamped into a particle's column a 64-slice segment at
a time, three fields each (`CrowdWithDuplicates.stamp_rows`). Through
``grid_sample`` every copy-segment writes its sampling grid (12 bytes a
voxel), reads it back, writes the rotated rows and adds them into the canvas:
1.7 ms for 64 rows of a 494^3 template on an L40, 0.25 s of a thick-ice
particle. On CUDA this kernel forms each voxel's grid coordinate from the
three terms `affine_sampling_grid` sums, samples trilinearly and adds into
the canvas in one pass, and gives the same values bit for bit: the terms are
summed in the same order, and the coordinate, the weights and the eight
neighbours' accumulation are rounded as ``grid_sample`` rounds them
(checked against it in ``tests/test_streamed_multislice.py``).
"""

from __future__ import annotations

import torch

from ._volume import affine_grid_terms, rotate_volume, rotation_affine

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton ships with CUDA torch on Linux
    triton = None

#: Output tile per program, (y, x): measured fastest of 1x128 to 32x32 for
#: 64 rows of a 494^3 template.
_BLOCK_Y = 8
_BLOCK_X = 32


def rotated_rows_terms(
    template_shape: tuple[int, int, int], theta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    The grid terms :func:`add_rotated_rows_` sums, for every row of one pose.

    Formed once per copy and reused for each segment it is stamped into:
    they are a dozen small operations, ~0.5 ms of host time, against a
    kernel that costs about as much.

    Parameters
    ----------
    template_shape : tuple of int
        ``(Z, Y, X)`` of the template rotated.
    theta : torch.Tensor
        ``(1, 3, 4)`` affine, as :func:`~specter.rotations.rotate_volume`
        takes it (``origin="relion"``, ``align_corners=False``).

    Returns
    -------
    tuple of torch.Tensor
        The x, y and z terms of :func:`~specter.rotations.affine_sampling_grid`,
        shapes ``(X, 3)``, ``(Y, 3)`` and ``(Z, 3)``.
    """
    nz, ny, nx = template_shape
    composed = rotation_affine(theta, nz, ny, nx, "relion", False, "real")
    gx, gy, gz = affine_grid_terms(composed, nz, ny, nx, False)
    return gx.reshape(nx, 3), gy.reshape(ny, 3), gz.reshape(nz, 3)


def add_rotated_rows_(
    out: torch.Tensor,
    template: torch.Tensor,
    theta: torch.Tensor,
    rows: slice,
    ys: slice,
    xs: slice,
    terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    ``out += rotate_volume(template, theta, padding_mode="zeros", z_rows=rows)[0][:, ys, xs]``.

    Bit for bit that sum, by ``grid_sample`` itself where the kernel does
    not apply (no Triton, a CPU or non-float32 tensor).

    Parameters
    ----------
    out : torch.Tensor
        ``(len(rows), len(ys), len(xs))``, modified in place; may be a view.
    template : torch.Tensor
        ``(Z, Y, X)`` volume rotated about the RELION origin.
    theta : torch.Tensor
        ``(1, 3, 4)`` affine, as :func:`~specter.rotations.rotate_volume`
        takes it.
    rows, ys, xs : slice
        The output rows and the y and x ranges of them added, in the
        template's own frame, with unit steps.
    terms : tuple of torch.Tensor, optional
        :func:`rotated_rows_terms` for `template` and `theta`, formed here
        when not given.

    Returns
    -------
    torch.Tensor
        `out`.
    """
    if not _fused(out, template):
        copy = rotate_volume(template, theta, padding_mode="zeros", z_rows=rows)[0]
        out += copy[:, ys, xs]
        return out
    n_rows, n_y, n_x = out.shape
    if n_rows == 0 or n_y == 0 or n_x == 0:
        return out
    if terms is None:
        terms = rotated_rows_terms(tuple(template.shape), theta)  # type: ignore[arg-type]
    gx, gy, gz = terms
    nz, ny, nx = template.shape
    grid = (triton.cdiv(n_y, _BLOCK_Y) * triton.cdiv(n_x, _BLOCK_X), n_rows)
    _add_rotated_rows_kernel[grid](
        template,
        out,
        gx,
        gy,
        gz[rows],
        nz,
        ny,
        nx,
        n_y,
        n_x,
        ys.start or 0,
        xs.start or 0,
        out.stride(0),
        out.stride(1),
        float(nz),
        float(ny),
        float(nx),
        BLOCK_Y=_BLOCK_Y,
        BLOCK_X=_BLOCK_X,
    )
    return out


def _fused(out: torch.Tensor, template: torch.Tensor) -> bool:
    """Whether the kernel takes these: Triton, CUDA float32, unit x strides."""
    return (
        triton is not None
        and out.is_cuda
        and template.is_cuda
        and out.dtype == torch.float32
        and template.dtype == torch.float32
        and template.is_contiguous()
        and out.stride(-1) == 1
        # int32 indexing
        and template.numel() < 2**31
        and out.storage_offset() + out.shape[0] * out.stride(0) < 2**31
    )


if triton is not None:
    # Every argument varies from copy to copy and segment to segment (the
    # canvas view's offset, the clipped extents), and Triton would otherwise
    # compile a variant for each one's divisibility by 16: seconds a particle.
    @triton.jit(
        do_not_specialize=[
            "tpl_ptr",
            "out_ptr",
            "gx_ptr",
            "gy_ptr",
            "gz_ptr",
            "D",
            "H",
            "W",
            "n_y",
            "n_x",
            "y0",
            "x0",
            "out_sz",
            "out_sy",
        ]
    )
    def _add_rotated_rows_kernel(
        tpl_ptr,
        out_ptr,
        gx_ptr,
        gy_ptr,
        gz_ptr,
        D,
        H,
        W,
        n_y,
        n_x,
        y0,
        x0,
        out_sz,
        out_sy,
        Df,
        Hf,
        Wf,
        BLOCK_Y: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = tl.program_id(1)
        nbx = tl.cdiv(n_x, BLOCK_X)
        lin = tl.arange(0, BLOCK_Y * BLOCK_X)
        yi = (pid // nbx) * BLOCK_Y + lin // BLOCK_X
        xi = (pid % nbx) * BLOCK_X + lin % BLOCK_X
        m = (yi < n_y) & (xi < n_x)
        y = y0 + yi
        x = x0 + xi
        # affine_sampling_grid's (gx + gy) + gz, per (x, y, z) component.
        cx = (
            tl.load(gx_ptr + x * 3, mask=m, other=0.0)
            + tl.load(gy_ptr + y * 3, mask=m, other=0.0)
        ) + tl.load(gz_ptr + r * 3)
        cy = (
            tl.load(gx_ptr + x * 3 + 1, mask=m, other=0.0)
            + tl.load(gy_ptr + y * 3 + 1, mask=m, other=0.0)
        ) + tl.load(gz_ptr + r * 3 + 1)
        cz = (
            tl.load(gx_ptr + x * 3 + 2, mask=m, other=0.0)
            + tl.load(gy_ptr + y * 3 + 2, mask=m, other=0.0)
        ) + tl.load(gz_ptr + r * 3 + 2)
        # grid_sample's unnormalisation (align_corners=False), zeros padding.
        ix = tl.fma(cx + 1.0, Wf, -1.0) * 0.5
        iy = tl.fma(cy + 1.0, Hf, -1.0) * 0.5
        iz = tl.fma(cz + 1.0, Df, -1.0) * 0.5
        fx = tl.floor(ix)
        fy = tl.floor(iy)
        fz = tl.floor(iz)
        x_lo = fx.to(tl.int32)
        y_lo = fy.to(tl.int32)
        z_lo = fz.to(tl.int32)
        wx0 = (fx + 1.0) - ix
        wx1 = ix - fx
        wy0 = (fy + 1.0) - iy
        wy1 = iy - fy
        wz0 = (fz + 1.0) - iz
        wz1 = iz - fz
        acc = tl.zeros([BLOCK_Y * BLOCK_X], dtype=tl.float32)
        # grid_sample's order: tnw, tne, tsw, tse, bnw, bne, bsw, bse.
        for k in tl.static_range(8):
            dz = k // 4
            dy = (k // 2) % 2
            dx = k % 2
            zz = z_lo + dz
            yy = y_lo + dy
            xx = x_lo + dx
            ok = m & (zz >= 0) & (zz < D) & (yy >= 0) & (yy < H)
            ok = ok & (xx >= 0) & (xx < W)
            v = tl.load(tpl_ptr + (zz * H + yy) * W + xx, mask=ok, other=0.0)
            wx = wx1 if dx == 1 else wx0
            wy = wy1 if dy == 1 else wy0
            wz = wz1 if dz == 1 else wz0
            acc = tl.where(ok, tl.fma(v, (wx * wy) * wz, acc), acc)
        ptr = out_ptr + r * out_sz + yi * out_sy + xi
        tl.store(ptr, tl.load(ptr, mask=m, other=0.0) + acc, mask=m)
