"""Tests for the saturating packer (`specter.specimen.packing._saturate`).

`test_packing_shape.py` holds the round trip through the renderer, which this
packer and `pack_shapes_3d` share.
"""

from __future__ import annotations

import pytest
import torch
from scipy import ndimage

from conftest import blob
from specter.rotations import build_affine_matrix, rotate_volume
from specter.specimen.packing import (
    build_species_mask,
    pack_saturated_3d,
    pack_shapes_3d,
)
from specter.specimen.packing._shape import cube_mask

VOXEL = 4.0
GRID = (30, 44, 70)  # a row spans more than one 64-bit word


def _masks() -> list[torch.Tensor]:
    big, small = blob(600, radius=9.0), blob(150, radius=5.0)
    big = big * torch.tensor([1.0, 0.6, 1.6])
    return [build_species_mask(c, VOXEL) for c in (big, small)]


def _footprints(masks, coords, rotations, species, pad=0):
    """Each copy's own footprint, on the grid with `pad` voxels around it."""
    out = []
    centre = torch.tensor(GRID) // 2 + pad
    grid = tuple(g + 2 * pad for g in GRID)
    for xyz, R, s in zip(coords, rotations, species):
        cube = cube_mask(masks[int(s)]).float()
        turned = rotate_volume(cube, build_affine_matrix(R[None]))[0] > 0.5
        at = torch.nonzero(turned) - cube.shape[0] // 2
        at = at + torch.round(xyz.flip(0) / VOXEL).long() + centre
        at = at[((at >= 0) & (at < torch.tensor(grid))).all(1)]
        f = torch.zeros(grid, dtype=torch.bool)
        f[tuple(at.T)] = True
        out.append(f)
    return torch.stack(out)


@pytest.mark.parametrize("clip", [True, False])
def test_nothing_more_fits_and_nothing_overlaps(clip):
    masks = _masks()
    species = torch.tensor([0] * 1500 + [1] * 40)
    obstacle = torch.zeros(GRID, dtype=torch.bool)
    obstacle[:, 10:14] = True
    n = 16
    coords, rotations, accepted, occ = pack_saturated_3d(
        masks,
        species,
        GRID,
        VOXEL,
        occupancy=obstacle,
        n_orientations=n,
        seed=3,
        clip_axes=(clip,) * 3,
    )
    prints = _footprints(masks, coords, rotations, species[accepted])
    assert torch.equal(prints.sum(0) + obstacle.int(), occ.int())

    # The larger species is not exhausted, so it must have run out of room:
    # each of its orientations is tried at every voxel, by brute force.
    of_big = species[accepted] == 0
    assert 0 < int(of_big.sum()) < 1500
    pad = 24
    # Past a wall it may cross, a copy still avoids the others' overhang.
    space = torch.nn.functional.pad(obstacle, (pad,) * 6, value=not clip)
    space = space | _footprints(masks, coords, rotations, species[accepted], pad).any(0)
    space = space[None, None].float()
    for R in torch.unique(rotations[of_big], dim=0):
        cube = cube_mask(masks[0]).float()
        turned = rotate_volume(cube, build_affine_matrix(R[None])) > 0.5
        h = cube.shape[0] // 2
        hits = torch.nn.functional.conv3d(space, turned[None].float())
        z = y = x = pad - h
        hits = hits[0, 0, z : z + GRID[0], y : y + GRID[1], x : x + GRID[2]]
        assert hits.round().min() >= 1


def test_packs_denser_than_random_draws_that_give_up():
    masks = _masks()
    species = torch.tensor([0] * 400 + [1] * 2000)
    kwargs = dict(seed=0, clip_axes=(True,) * 3)
    *_, tight = pack_saturated_3d(masks, species, GRID, VOXEL, **kwargs)
    *_, loose = pack_shapes_3d(masks, species, GRID, VOXEL, **kwargs)
    assert tight.float().mean() > 1.05 * loose.float().mean()


def test_gap_keeps_copies_apart_and_packs_less_densely():
    masks = _masks()
    species = torch.tensor([0] * 200 + [1] * 200)
    filled = []
    for gap in (0.0, 8.0, 16.0):
        coords, rotations, accepted, occ = pack_saturated_3d(
            masks, species, GRID, VOXEL, gap=gap, seed=1, clip_axes=(True,) * 3
        )
        filled.append(float(occ.float().mean()))
        prints = _footprints(masks, coords, rotations, species[accepted])
        for i in range(0, len(prints), 7):
            others = (prints.sum(0) - prints[i].int()) > 0
            away = ndimage.distance_transform_edt(~others.numpy()) * VOXEL
            # The clearance is turned with the molecule, which interpolates, so
            # it can fall short by the rounding of one voxel.
            assert away[prints[i].numpy()].min() > gap - VOXEL * (gap > 0)
    assert filled[0] > filled[1] > filled[2] > 0


def test_gap_below_a_voxel_warns():
    with pytest.warns(UserWarning, match="no effect"):
        pack_saturated_3d(_masks(), torch.zeros(1).long(), (8, 8, 8), VOXEL, gap=1.0)


def test_seeded_packing_repeats_and_leaves_the_global_stream_alone():
    masks, species = _masks(), torch.tensor([0] * 100 + [1] * 100)
    before = torch.get_rng_state()
    first = pack_saturated_3d(masks, species, GRID, VOXEL, seed=5)
    assert torch.equal(torch.get_rng_state(), before)
    again = pack_saturated_3d(masks, species, GRID, VOXEL, seed=5)
    other = pack_saturated_3d(masks, species, GRID, VOXEL, seed=6)
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not torch.equal(first[3], other[3])


def test_exact_counts_are_met_where_there_is_room():
    masks = _masks()
    *_, accepted, _ = pack_saturated_3d(
        masks, torch.tensor([0] * 5 + [1] * 9), GRID, VOXEL, seed=0
    )
    assert sorted(accepted.tolist()) == list(range(14))


def test_a_full_volume_takes_nothing():
    full = torch.ones(GRID, dtype=torch.bool)
    coords, rotations, accepted, occ = pack_saturated_3d(
        _masks(), torch.zeros(4).long(), GRID, VOXEL, occupancy=full, seed=0
    )
    assert len(coords) == len(rotations) == len(accepted) == 0
    assert occ.all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_packs_as_densely_as_the_cpu():
    masks, species = _masks(), torch.tensor([0] * 400 + [1] * 2000)
    fill = [
        float(
            pack_saturated_3d(masks, species, GRID, VOXEL, seed=0, device=d)[3]
            .float()
            .mean()
        )
        for d in ("cpu", "cuda")
    ]
    assert fill[0] == pytest.approx(fill[1], rel=0.05)
