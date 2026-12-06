"""
`add_weighted_ice_`: blend one slab of a particle's ice in a single pass.

`Specimen`'s streamed column blends each 64-slice segment's ice from the
occupancy its damaged fields were stamped with: the free fraction
``clamp(1 - occupancy, 0, 1)``, stored as float16 as
:func:`~specter.imaging._stages.free_fraction` stores it, weights the ice,
reflect-padded into the FFT margin, which is added to the potential. Written
as tensor operations that is nine passes over a 1024^2 x 64 slab (4.4 ms of
a segment on an L40, 0.12 s a particle); this kernel reads the occupancy,
gathers the ice and updates the potential once, with every value rounded as
the tensor operations round it (no fused multiply-add), so the slab is the
same bit for bit.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton ships with CUDA torch on Linux
    triton = None

_BLOCK = 1024


def fused(V: torch.Tensor, ice: torch.Tensor, occupancy: torch.Tensor) -> bool:
    """Whether :func:`add_weighted_ice_` runs as a kernel for these tensors."""
    tensors = (V, ice, occupancy)
    return (
        triton is not None
        and all(t.is_cuda and t.dtype == torch.float32 for t in tensors)
        and all(t.is_contiguous() for t in tensors)
        and all(t.numel() < 2**31 for t in tensors)
    )


def add_weighted_ice_(
    V: torch.Tensor,
    ice: torch.Tensor,
    start: int,
    pad: int,
    occupancy: torch.Tensor,
) -> torch.Tensor:
    """
    ``V += reflect_pad(ice[start:start + Z], pad) * half(clamp(1 - occupancy, 0, 1))``.

    Parameters
    ----------
    V : torch.Tensor
        ``(Z, P, P)`` slab of potential, ``P = N + 2 pad``; modified in place.
    ice : torch.Tensor
        ``(nz, N, N)`` unweighted ice canvas of the whole column.
    start : int
        The slab's first slice in the column.
    pad : int
        Reflect padding on each side of the canvas, as
        :func:`~specter.imaging._stages.reflect_index` gathers it.
    occupancy : torch.Tensor
        ``(Z, P, P)`` occupancy of the slab, unclamped.

    Returns
    -------
    torch.Tensor
        `V`.

    Notes
    -----
    CUDA float32 contiguous tensors only (:func:`fused`); the caller keeps
    the tensor-operation form for the rest.
    """
    Z, P, _ = V.shape
    N = ice.shape[-1]
    if Z == 0:
        return V
    grid = (Z * P, triton.cdiv(P, _BLOCK))
    _add_weighted_ice_kernel[grid](
        V,
        occupancy,
        ice,
        P,
        N,
        pad,
        start,
        BLOCK=_BLOCK,
        enable_fp_fusion=False,
    )
    return V


if triton is not None:

    @triton.jit(
        do_not_specialize=["v_ptr", "occ_ptr", "ice_ptr", "P", "N", "pad", "start"]
    )
    def _add_weighted_ice_kernel(
        v_ptr,
        occ_ptr,
        ice_ptr,
        P,
        N,
        pad,
        start,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)  # z * P + y
        z = row // P
        y = row % P
        x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = x < P
        # reflect_index: |i| below zero, 2 (N - 1) - i past the end.
        ry = y - pad
        ry = tl.where(ry < 0, -ry, ry)
        ry = tl.where(ry >= N, 2 * (N - 1) - ry, ry)
        rx = x - pad
        rx = tl.where(rx < 0, -rx, rx)
        rx = tl.where(rx >= N, 2 * (N - 1) - rx, rx)
        ice = tl.load(ice_ptr + ((start + z) * N + ry) * N + rx, mask=m, other=0.0)
        offs = row.to(tl.int64) * P + x
        occ = tl.load(occ_ptr + offs, mask=m, other=0.0)
        free = tl.minimum(tl.maximum(-occ + 1.0, 0.0), 1.0)
        free = free.to(tl.float16).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=m, other=0.0)
        tl.store(v_ptr + offs, v + ice * free, mask=m)
