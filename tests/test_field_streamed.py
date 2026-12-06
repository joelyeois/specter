"""
A micrograph field built and propagated a z-slab at a time against the
volume assembled whole (`MicrographSpecimenGenerator.slabs`,
`IterativeScattering.multislice_slabs`, `Field.scatter`).
"""

from __future__ import annotations

import pytest
import torch

from specter.ice import IceBank
from specter.ice._blend import _blend_ice_slabwise
from specter.imaging import Field
from specter.random_seed import seeded_rng
from specter.scattering import IterativeScattering
from specter.settings import Crowding, Ice
from specter.specimen import MicrographSpecimenGenerator

NXY, NZ, PIXEL = 48, 40, 2.0


def _template() -> torch.Tensor:
    V = torch.zeros(12, 12, 12)
    V[4:8, 3:9, 4:8] = 5.0
    return V


def _generator(bank: IceBank | None) -> MicrographSpecimenGenerator:
    return MicrographSpecimenGenerator(
        _template(),
        PIXEL,
        NXY,
        nz=NZ,
        crowding=Crowding(min_distance=18.0),
        ice=Ice(model="gd") if bank is not None else Ice(),
        icemaker=bank,
        progressbars=False,
    )


@pytest.mark.parametrize("slices", [2, 8])
def test_slabs_make_up_the_slab_blended_volume_bit_for_bit(slices: int) -> None:
    """
    The slabs are the volume the crowd stamps whole and the host-volume blend
    ices, for the same draws, exactly: also with slabs thinner than the
    occupancy blur's halo, which then reaches across more than one of them.
    """
    bank = IceBank(progressbars=False)
    slab_voxels = NXY * NXY * slices

    engine = _generator(bank)
    with seeded_rng(3):
        V = engine.crowd().reshape(1, NZ, NXY, NXY)
        _blend_ice_slabwise(
            V,
            bank,
            PIXEL,
            full_potential=engine._occupancy_reference(),
            slab_voxels=slab_voxels,
        )

    engine = _generator(bank)
    with seeded_rng(3):
        slabs = engine.slabs(slab_voxels=slab_voxels)
    parts, z = [], 0
    for z0, z1, slab in slabs:
        assert z0 == z and slab.shape == (1, z1 - z0, NXY, NXY)
        parts.append(slab.clone())
        z = z1
    assert z == NZ and len(parts) > 2
    assert torch.equal(torch.cat(parts, 1), V)


def test_slabs_without_ice_are_the_crowd() -> None:
    engine = _generator(None)
    with seeded_rng(5):
        want = engine.crowd()
    engine = _generator(None)
    with seeded_rng(5):
        slabs = engine.slabs(slab_voxels=NXY * NXY * 7)
    got = torch.cat([s for _, _, s in slabs], 1)
    assert torch.equal(got[0], want)


def test_multislice_slabs_is_multislice_bit_for_bit() -> None:
    torch.manual_seed(0)
    V = torch.rand(1, 11, 32, 32) * 4.0
    scattering = IterativeScattering(
        32, 1.0, 300.0, scattering_model="multislice", oversample=2, crop=False
    )
    want = scattering(V, pose=0)
    got = scattering.multislice_slabs(V.split(3, dim=1))
    assert torch.equal(got, want)


def _field(device: str) -> Field:
    bank = IceBank(progressbars=False).to(device)
    ice = Ice(model="gd", thickness=NZ * PIXEL)
    return Field(
        _template(), PIXEL, NXY, nz=NZ, crowding=Crowding(min_distance=18.0)
    ).solvate(ice, icemaker=bank)


def test_field_scatter_is_draw_then_scatter_on_the_cpu() -> None:
    """On the host the volume is drawn whole, and the wave is that of
    `draw().scatter()`."""
    field = _field("cpu")
    beam = dict(voltage=300.0, scattering_model="multislice", oversample=2)
    with torch.no_grad():
        want = field.draw(seed=1, index=2, **beam).scatter(**beam)
        got = field.scatter(seed=1, index=2, **beam)
    assert torch.equal(got.array, want.array)
    assert got.defocus_shift == want.defocus_shift


@pytest.mark.skipif(not torch.cuda.is_available(), reason="streams on a device")
def test_field_scatter_streams_the_drawn_volume(monkeypatch) -> None:
    """On a device the volume is never assembled, and the wave is the
    assembled volume's."""
    field = _field("cuda")
    beam = dict(
        voltage=300.0, scattering_model="multislice", oversample=2, device="cuda"
    )
    with torch.no_grad():
        want = field.draw(seed=1, index=2, **beam).scatter(**beam)
        monkeypatch.setattr(
            MicrographSpecimenGenerator,
            "assemble",
            lambda *a, **k: pytest.fail("the streamed path assembled the volume"),
        )
        got = field.scatter(seed=1, index=2, **beam)
    torch.testing.assert_close(got.array, want.array, rtol=1e-6, atol=1e-6)
    assert got.defocus_shift == want.defocus_shift
