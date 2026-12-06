"""
Multislice over a volume built a slab at a time (`Scattering.multislice_stream`,
`Specimen._slabs`) against the whole-volume path it replaces.

The streamed path claims the same exit wave bit for bit, and the same
gradients; both are checked on the CPU, where every operation involved is
deterministic.
"""

from __future__ import annotations

import pytest
import torch

from specter import rotations
from specter.crowding import CrowdWithDuplicates
from specter.imaging import Exposure, Poses, Specimen
from specter.scattering import Scattering

VOLTAGE = 300.0
PIXEL = 2.0
NXY = 32


def _template() -> torch.Tensor:
    V = torch.zeros(NXY, NXY, NXY)
    V[11:21, 12:19, 13:18] = 4.0
    V[14:17, 14:17, 8:24] = 9.0
    return V


def _poses(n: int) -> Poses:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        quats = rotations.random_quaternion(n).reshape(n, 4)
        shifts = (torch.rand(n, 2) - 0.5) * 6.0
    return Poses(quats, shifts, torch.arange(n))


def _scatter(specimen: Specimen, stream: bool, **kwargs) -> torch.Tensor:
    previous = Specimen.stream_multislice
    Specimen.stream_multislice = stream
    try:
        return specimen.scatter(**kwargs).array
    finally:
        Specimen.stream_multislice = previous


@pytest.mark.parametrize("sign", ["negative", "positive"])
@pytest.mark.parametrize("segment", [8, 24, 40])
def test_streamed_slabs_give_the_whole_volume_s_wave(sign: str, segment: int) -> None:
    """Any segment size, an nz that is no multiple of it, either traversal."""
    g = torch.Generator().manual_seed(0)
    V = torch.randn(2, 45, 24, 24, generator=g)
    absorption = torch.rand(2, 45, 24, 24, generator=g) * 0.1
    s = Scattering(
        24, 1.0, VOLTAGE, ews_curvature_sign=sign, oversample=2, progressbars=False
    )
    whole = s.multislice(V, absorption_potential=absorption)
    calls = []

    def slab(start: int, end: int):
        calls.append((start, end))
        return V[:, start:end].clone(), absorption[:, start:end].clone()

    streamed = s.multislice_stream(slab, 45, 24, segment=segment)
    assert torch.equal(streamed, whole)
    assert sorted(calls)[0][0] == 0 and max(end for _, end in calls) == 45
    if sign == "positive":
        assert calls[0][1] == 45  # the beam enters at the last slice


def test_rotating_some_rows_gives_those_rows() -> None:
    torch.manual_seed(0)
    V = torch.rand(20, 20, 20)
    theta = rotations.build_affine_matrix(rotations.random_rotation_matrix(2))
    whole = rotations.rotate_volume(V, theta, padding_mode="zeros")
    rows = rotations.rotate_volume(V, theta, padding_mode="zeros", z_rows=slice(5, 13))
    assert torch.equal(rows, whole[:, 5:13])


def test_stamping_rows_gives_the_crowded_canvas() -> None:
    template = _template()
    crowd = CrowdWithDuplicates(
        template, PIXEL, 20.0, nxy_out=48, nz_out=70, progressbars=False
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        whole = crowd(into=torch.zeros(70, 48, 48))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        placed = crowd.placements()
    assert placed is not None and len(placed[1]) > 1
    slabs = [
        crowd.stamp_rows(torch.zeros(min(16, 70 - z), 48, 48), z, placed)
        for z in range(0, 70, 16)
    ]
    assert torch.equal(torch.cat(slabs), whole)


def test_a_dressed_specimen_streams_to_the_same_wave() -> None:
    """
    Crowded, in exposure-filtered library ice, damaged and absorbing: the
    posed-fields path, which a particle stack in thick ice takes.
    """
    poses = _poses(2)
    specimen = (
        Specimen(_template(), PIXEL, molecular_mass=2.0e5)
        .crowd(min_distance=40.0)
        .solvate(model="gd", thickness=150.0, motion_variance=0.38)
        .damage()
    )
    kwargs = dict(
        poses=poses,
        voltage=VOLTAGE,
        exposure=Exposure(40.0, n_frames=8),
        seed=7,
        absorption_model="inelastic_mfp",
        inelastic_mfp_specimen=2460.0,
        inelastic_mfp_solvent=3950.0,
        rotate_mode="exact",
        pad_fft=True,
    )
    assert specimen._can_pose_fields(
        specimen_propagation(kwargs), 7, kwargs["exposure"], torch.full((2,), 40.0)
    )
    with torch.no_grad():
        whole = _scatter(specimen, False, **kwargs)
        streamed = _scatter(specimen, True, **kwargs)
    assert specimen.nz > NXY
    assert torch.equal(streamed, whole)


def specimen_propagation(kwargs: dict):
    from specter.settings import Propagation

    return Propagation(
        absorption_model=kwargs["absorption_model"],
        inelastic_mfp_specimen=kwargs["inelastic_mfp_specimen"],
        inelastic_mfp_solvent=kwargs["inelastic_mfp_solvent"],
        rotate_mode=kwargs["rotate_mode"],
        pad_fft=kwargs["pad_fft"],
    )


@pytest.mark.parametrize("rotate_mode", ["exact", "real"])
def test_a_reconstruction_s_gradients_survive_streaming(rotate_mode: str) -> None:
    """
    The bare specimen a `Reconstructor` scatters, streamed and checkpointed
    per segment, against the whole volume with every slice kept: the same
    wave and the same gradients in the map and in the poses.
    """
    poses = _poses(2)

    def run(stream: bool, checkpoint: bool):
        V = _template().clone().requires_grad_(True)
        quats = poses.quaternions.clone().requires_grad_(True)
        shifts = poses.shifts.clone().requires_grad_(True)
        previous = Scattering.checkpoint_segments
        Scattering.checkpoint_segments = checkpoint
        try:
            wave = _scatter(
                Specimen(V, PIXEL),
                stream,
                poses=Poses(quats, shifts, poses.ids),
                voltage=VOLTAGE,
                rotate_mode=rotate_mode,
                pad_fft=True,
            )
        finally:
            Scattering.checkpoint_segments = previous
        weights = torch.linspace(0.5, 1.5, wave.shape[-1])
        loss = (wave.abs() ** 2 * weights).sum()
        loss.backward()
        return wave.detach(), V.grad, quats.grad, shifts.grad

    reference = run(stream=False, checkpoint=False)
    streamed = run(stream=True, checkpoint=True)
    assert torch.equal(streamed[0], reference[0])
    for got, want in zip(streamed[1:], reference[1:]):
        assert want is not None and float(want.abs().max()) > 0
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6 * want.abs().max())


def test_the_streamed_estimate_drops_the_full_depth_canvas() -> None:
    """In thick ice the streamed path holds no padded canvas of the full
    depth, so its estimate is far below the whole-volume one and grows with
    the batch by less than a padded canvas per particle."""
    from specter.memory import estimate_peak_bytes

    args = (512, 1709, 1024, 2, True, "real", "cpu")
    whole = estimate_peak_bytes(1, *args)
    streamed = estimate_peak_bytes(1, *args, streamed=True)
    assert streamed < 0.7 * whole
    per_particle = estimate_peak_bytes(2, *args, streamed=True) - streamed
    assert 0 < per_particle < 1709 * 1024**2 * 4


@pytest.mark.parametrize("sign", ["negative", "positive"])
def test_thick_slices_project_their_voxels(sign: str) -> None:
    """
    A slice of k voxels transmits their summed potential and propagates over
    their depth. On a weak, uncorrelated random potential (rougher in depth
    than any molecule or ice) the wave moves by a few percent of its
    contrast; a uniform absorber attenuates by the same total depth either
    way, the thinner remainder group included (45 slices in groups of 4).
    """
    g = torch.Generator().manual_seed(0)
    V = torch.rand(1, 45, 24, 24, generator=g) * 0.5
    kwargs = dict(
        ews_curvature_sign=sign,
        oversample=2,
        progressbars=False,
        uniform_absorption=0.4,
    )
    thin = Scattering(24, 1.0, VOLTAGE, **kwargs).multislice(V)
    thick = Scattering(24, 1.0, VOLTAGE, slice_voxels=4, **kwargs).multislice(V)
    one = Scattering(24, 1.0, VOLTAGE, slice_voxels=1, **kwargs).multislice(V)
    assert torch.equal(one, thin)
    assert thick.abs().mean() == pytest.approx(float(thin.abs().mean()), rel=1e-5)
    rel = float((thick - thin).norm() / (thin - thin.mean()).norm())
    assert 0 < rel < 0.05


def test_slice_thickness_rounds_to_voxels_and_is_multislice_only() -> None:
    from specter.settings import Propagation

    assert Propagation().slice_voxels(0.731) == 1
    assert Propagation(slice_thickness=2.2).slice_voxels(0.731) == 3
    assert Propagation(slice_thickness=0.2).slice_voxels(0.731) == 1
    with pytest.raises(ValueError, match="multislice"):
        Propagation(scattering_model="rytov", slice_thickness=2.0)
    with pytest.raises(ValueError, match="positive"):
        Propagation(slice_thickness=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_host_sample_streams_the_device_resident_wave() -> None:
    """A micrograph volume left on the host is propagated a slice at a time
    from there; the wave is the one the device-resident volume gives."""
    from specter.imaging import Sample

    g = torch.Generator().manual_seed(0)
    volume = torch.rand(1, 40, 64, 64, generator=g) * 2.0
    absorption = torch.rand(1, 40, 64, 64, generator=g) * 0.1
    host = Sample(volume, 1.0, absorption=absorption)
    device = Sample(volume.cuda(), 1.0, absorption=absorption.cuda())
    kwargs = dict(voltage=VOLTAGE, device="cuda", oversample=2)
    streamed = host.scatter(**kwargs).array
    resident = device.scatter(**kwargs).array
    assert host.volume.device.type == "cpu"
    assert torch.equal(streamed, resident)


@pytest.mark.parametrize("thickness", [150.0, 300.0])
def test_an_undamaged_specimen_in_ice_streams_to_the_same_wave(
    thickness, monkeypatch
) -> None:
    """
    Crowded and in exposure-filtered library ice, undamaged: the shipped
    particle config's path, whose ice blend reads an occupancy blurred
    across chunk edges from rows it has already iced. It streams in a column
    deeper than the box (two and three chunks here); box-deep it keeps the
    whole volume, which is faster there and holds no more.
    """
    poses = _poses(2)
    specimen = (
        Specimen(_template(), PIXEL, molecular_mass=2.0e5)
        .crowd(min_distance=40.0)
        .solvate(model="gd", thickness=thickness, motion_variance=0.38)
    )
    kwargs = dict(
        poses=poses,
        voltage=VOLTAGE,
        exposure=Exposure(40.0, n_frames=8),
        seed=7,
        rotate_mode="exact",
        pad_fft=True,
    )
    calls = []
    blended = Specimen._blended_slabs

    def spy(self, *args, **kw):
        calls.append(1)
        return blended(self, *args, **kw)

    monkeypatch.setattr(Specimen, "_blended_slabs", spy)
    with torch.no_grad():
        whole = _scatter(specimen, False, **kwargs)
        streamed = _scatter(specimen, True, **kwargs)
    assert calls, "the streamed path was not taken"
    assert torch.equal(streamed, whole)


def test_rotating_several_volumes_gives_each_one_s_rotation() -> None:
    """One NUFFT point set for every field is each field's own rotation, bit for bit."""
    from specter.rotations._exact import rotate_volume_exact, rotate_volumes_exact

    g = torch.Generator().manual_seed(3)
    volumes = [torch.rand(20, 20, 20, generator=g) for _ in range(3)]
    for v in volumes:
        v[:3] = 0.0
    R = rotations.random_rotation_matrix(2).reshape(2, 3, 3)
    theta = rotations.build_affine_matrix(R, torch.rand(2, 3, generator=g) * 0.05)
    together = rotate_volumes_exact(volumes, theta)
    for v, got in zip(volumes, together):
        assert torch.equal(got, rotate_volume_exact(v, theta))


def test_a_crowd_that_has_stamped_still_pickles() -> None:
    import pickle

    crowd = CrowdWithDuplicates(
        _template(), PIXEL, 20.0, nxy_out=48, nz_out=70, progressbars=False
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        placed = crowd.placements()
    crowd.stamp_rows(torch.zeros(16, 48, 48), 0, placed)
    assert "_stamp_plans" in crowd.__dict__
    clone = pickle.loads(pickle.dumps(crowd))
    assert "_stamp_plans" not in clone.__dict__
    assert "_stamp_plans" in crowd.__dict__


def test_the_fused_ice_filter_is_the_convolution_then_the_filter() -> None:
    """The water kernel and the exposure envelope applied as one transform."""
    from specter.fft import apply_radial_envelope_, convolve_periodic_radial_
    from specter.potential import potential_from_deltas

    g = torch.Generator().manual_seed(5)
    deltas = torch.rand(23, 18, 20, generator=g)
    kernel = torch.rand(5, 5, 5, generator=g)

    def envelope(k: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((k / 0.2) ** 2))

    two_step = potential_from_deltas(
        deltas.clone(), kernel, backend="fftconvolve", boundary="periodic"
    )
    apply_radial_envelope_(two_step, 1.3, envelope)
    fused = deltas.clone()
    convolve_periodic_radial_(fused, kernel, 1.3, envelope)
    torch.testing.assert_close(
        fused, two_step, rtol=0, atol=1e-5 * two_step.abs().max()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_stamping_kernel_gives_grid_sample_s_rows() -> None:
    """`add_rotated_rows_` on CUDA: the rows rotate_volume gives, added, bit for bit."""
    from specter.rotations._stamp import add_rotated_rows_, rotated_rows_terms

    g = torch.Generator(device="cuda").manual_seed(0)
    template = torch.rand(41, 41, 41, device="cuda", generator=g)
    canvas = torch.rand(30, 90, 90, device="cuda", generator=g)
    for seed in range(4):
        torch.manual_seed(seed)
        R = rotations.random_rotation_matrix(1).reshape(1, 3, 3).cuda()
        theta = rotations.build_affine_matrix(R, (torch.rand(1, 3) * 0.02).cuda())
        rows, ys, xs = slice(5 + seed, 25 + seed), slice(2, 41), slice(0, 37)
        want = canvas.clone()
        copy = rotations.rotate_volume(
            template, theta, padding_mode="zeros", z_rows=rows
        )[0]
        want[3:23, 10:49, 20:57] += copy[:, ys, xs]
        got = canvas.clone()
        terms = rotated_rows_terms(tuple(template.shape), theta) if seed % 2 else None
        add_rotated_rows_(
            got[3:23, 10:49, 20:57], template, theta, rows, ys, xs, terms=terms
        )
        assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("pad", [0, 16])
def test_the_ice_blend_kernel_gives_the_tensor_operations(pad: int) -> None:
    from specter.imaging import _stages

    g = torch.Generator(device="cuda").manual_seed(1)
    n, z = 32, 12
    size = n + 2 * pad
    ice = torch.rand(1, 40, n, n, device="cuda", generator=g) * 5.0
    V = torch.randn(1, z, size, size, device="cuda", generator=g)
    occupancy = torch.randn(1, z, size, size, device="cuda", generator=g) * 0.7 + 0.5
    want = V.clone()
    free = occupancy.clone().neg_().add_(1.0).clamp_(0.0, 1.0).to(torch.float16)
    _stages.solvate_slab(want, [ice], 7, pixel_size=1.0, nxy=n, pad=pad, free=free)
    got = V.clone()
    _stages.solvate_occupied_slab(
        got, [ice], 7, pixel_size=1.0, nxy=n, pad=pad, occupancy=occupancy.clone()
    )
    assert torch.equal(got, want)
