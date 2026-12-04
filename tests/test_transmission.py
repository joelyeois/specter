"""`scattering._kernels.transmission`: the multislice transmission function with
its scalars folded into the resampling weights, formed a group of slices at a time."""

from __future__ import annotations

import pytest
import torch

from specter.scattering import Scattering, _kernels
from specter.scattering._kernels import fine_grid_potential, transmission

VOLTAGE = 300e3


def _potential(
    shape: tuple[int, ...], dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    v = torch.rand(shape, generator=g, dtype=dtype)
    return (
        torch.nn.functional.avg_pool2d(v.flatten(0, -3)[:, None], 3, 1, 1).view(shape)
        * 30
    )


@pytest.mark.parametrize("n", [16, 17])
@pytest.mark.parametrize("factor", [1, 2, 3])
@pytest.mark.parametrize("absorptive", [False, True])
def test_transmission_is_the_exponential_of_the_fine_grid_potential(
    n: int, factor: int, absorptive: bool
) -> None:
    v = _potential((2, 3, n, n))
    if absorptive:
        v = torch.complex(v, 0.05 * v.roll(1, -1))
    want = torch.exp(1j * 0.004 * fine_grid_potential(v, factor, 0.07))
    got = transmission(v, factor, 0.004, 0.07)
    assert got.dtype == torch.complex128
    torch.testing.assert_close(got, want, rtol=0, atol=1e-13)


def test_transmission_gradient_matches_the_unfolded_form() -> None:
    v = _potential((1, 2, 16, 16)).requires_grad_()

    def loss(t: torch.Tensor) -> torch.Tensor:
        return (t.real * torch.linspace(0, 1, t.shape[-1])).sum() + t.imag.pow(2).sum()

    (want,) = torch.autograd.grad(
        loss(torch.exp(1j * 0.01 * fine_grid_potential(v, 2, 0.07))), v
    )
    (got,) = torch.autograd.grad(loss(transmission(v, 2, 0.01, 0.07)), v)
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0)


def test_a_reused_scratch_spectrum_gives_the_same_transmission() -> None:
    v = _potential((1, 4, 16, 16), torch.float32)
    out: dict = {}
    with torch.no_grad():
        first = transmission(v, 2, 0.004, 0.07, scratch=out)
        again = transmission(v.flip(1), 2, 0.004, 0.07, scratch=out)
        third = transmission(v, 2, 0.004, 0.07, scratch=out)
    assert len(out) == 1
    assert torch.equal(first, transmission(v, 2, 0.004, 0.07))
    assert torch.equal(first, third)
    assert not torch.equal(first, again)
    # Under autograd every call gets its own array.
    grad_cache: dict = {}
    transmission(v.clone().requires_grad_(), 2, 0.004, 0.07, scratch=grad_cache)
    assert not grad_cache


def test_the_group_size_follows_the_cache_budget() -> None:
    assert _kernels.transmission_group(256, 1) == _kernels._MULTISLICE_SLICE_CHUNK
    assert _kernels.transmission_group(1024, 1) == 4
    assert _kernels.transmission_group(1024, 4) == 1
    assert _kernels.transmission_group(4096, 1) == 1


@pytest.mark.parametrize("budget", [1, 2**40])
@pytest.mark.parametrize("uniform", [0.0, 0.3])
@pytest.mark.parametrize("slice_voxels", [1, 3])
def test_the_exit_wave_does_not_depend_on_the_transmission_group(
    monkeypatch: pytest.MonkeyPatch, budget: int, uniform: float, slice_voxels: int
) -> None:
    V = _potential((2, 21, 24, 24), torch.float32)
    kwargs = dict(
        oversample=2,
        uniform_absorption=uniform,
        slice_voxels=slice_voxels,
        progressbars=False,
    )
    want = Scattering(24, 1.0, VOLTAGE, **kwargs).multislice(V)
    monkeypatch.setattr(_kernels, "_TRANSMISSION_GROUP_BYTES", budget)
    got = Scattering(24, 1.0, VOLTAGE, **kwargs).multislice(V)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
