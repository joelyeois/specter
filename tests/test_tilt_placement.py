"""
Placement of a tilt series' fields when they do not all fit on the device.

The propagator's two fields stay on the device longest; the render's fields
(the damage spectrum, its scratch and the solvent remainder) leave it first and
are streamed through it per tilt. Every tier must image what the all-resident
series images.
"""

import warnings

import pytest
import torch

from specter.cpu_threads import limited_cpu_threads
from specter.fft import RadialSpectrum
from specter.imaging import Exposure, Poses, Sample, TiltSeries
from specter.settings import Ice, Propagation

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# The settings of a thick damaged specimen: multislice with the mean-free-path
# absorption field, damage to the specimen and a cubic spline.
MULTISLICE_MFP = Propagation(
    scattering_model="multislice",
    absorption_model="inelastic_mfp",
    alpha=0.0,
    oversample=2,
)


def _series() -> TiltSeries:
    volume = torch.zeros(1, 24, 64, 64)
    volume[:, 8:16, 20:44, 20:44] = 3.0
    with limited_cpu_threads(1):
        return Sample.from_volume(volume, 2.0).tilt_series(
            Poses.tilt_series(torch.tensor([0.0, 30.0, -50.0]), axis="y"),
            Exposure.tilt_series(3.0, 3, n_frames=4),
            voltage=300.0,
            micrograph_size=48,
            ice=Ice(model="random"),
            damaged=True,
            interpolation="cubic",
            seed=5,
            propagation=MULTISLICE_MFP,
        )


def _waves(series: TiltSeries) -> torch.Tensor:
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.cat(
            [series.scatter(i, device="cuda").array.cpu() for i in range(len(series))]
        )


def _resident_bytes(series: TiltSeries, names: list[str]) -> int:
    return sum(n for name, n in series._residents() if name in names)


def test_a_capped_device_keeps_the_propagated_fields_and_images_the_same() -> None:
    """
    With room for the volume and its absorption but not the render's fields,
    those two stay on the device and the spectrum, its scratch and the solvent
    are streamed from the host: the images are the all-resident series' to the
    bit, since every block is the same batch of transforms.
    """
    want = _waves(_series())

    capped = _series()
    assert [name for name, _ in capped._residents()] == [
        "volume",
        "absorption",
        "work",
        "_solvent",
        "spectrum",
    ]
    capped._workspace = lambda: 0  # type: ignore[method-assign]
    capped._device_budget = _resident_bytes(capped, ["volume", "absorption"]) + 1
    got = _waves(capped)

    homes = {name: device.type for name, device in capped._homes.items()}
    assert homes == {
        "volume": "cuda",
        "absorption": "cuda",
        "work": "cpu",
        "_solvent": "cpu",
        "spectrum": "cpu",
    }
    assert torch.equal(got, want)


@pytest.mark.parametrize("kept", [3, 1, 0])
def test_every_placement_tier_images_the_same(kept: int) -> None:
    """
    Down to the volume alone on the host, every tier images the all-resident
    series. With a field the propagator reads on the host, its slices are
    interpolated from a block of it copied to the device, which rounds
    differently (measured 7e-6 on a unit wave).
    """
    want = _waves(_series())
    series = _series()
    series._kept = kept
    series._kept_device = torch.device("cuda", torch.cuda.current_device())
    got = _waves(series)
    on_device = [n for n, d in series._homes.items() if d.type == "cuda"]
    assert on_device == [n for n, _ in series._residents()][:kept]
    if kept >= 2:
        assert torch.equal(got, want)
    else:
        torch.testing.assert_close(got, want, rtol=0, atol=1e-4)


def test_an_oom_mid_render_moves_one_more_field_off_and_retries(monkeypatch) -> None:
    """An out-of-memory error during a tilt evicts the next field and redoes it."""
    want = _waves(_series())
    series = _series()
    original = RadialSpectrum.filter_into
    calls = {"n": 0}

    def fail_once(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError("injected")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RadialSpectrum, "filter_into", fail_once)
    got = _waves(series)
    assert series._homes["spectrum"].type == "cpu"
    assert series._homes["_solvent"].type == "cuda"
    assert torch.equal(got, want)


def _scatter_tilt(series: TiltSeries, i: int, device: str):
    return series.scatter(i, device=device).array.cpu(), None


@pytest.mark.parametrize(
    "devices",
    [
        ["cuda:0", "cuda:0", "cuda:0"],
        pytest.param(
            ["cuda:0", "cuda:1"],
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="needs two GPUs"
            ),
        ),
    ],
)
@pytest.mark.parametrize("motion_variance", [None, 0.38])
def test_tilts_shared_among_devices_image_what_one_device_does(
    devices: list[str], motion_variance: float | None
) -> None:
    """
    Each device images the tilts it takes with a replica of the series, which
    renders its own volume and shares the fields it only reads: the stack is
    the one device's to the bit, whichever device takes which tilt. Three
    replicas on one device exercise the sharing without a second GPU.
    """
    from specter.pipelines._tiltseries import _image_tilts

    n = 5
    doses = torch.linspace(2.0, 4.0, n) if motion_variance else 3.0

    def series() -> TiltSeries:
        volume = torch.zeros(1, 24, 64, 64)
        volume[:, 8:16, 20:44, 20:44] = 3.0
        with limited_cpu_threads(1):
            return Sample.from_volume(volume, 2.0).tilt_series(
                Poses.tilt_series(torch.linspace(-60.0, 60.0, n), axis="y"),
                Exposure.tilt_series(doses, n, n_frames=4),
                voltage=300.0,
                micrograph_size=48,
                ice=Ice(model="random", motion_variance=motion_variance),
                damaged=True,
                interpolation="cubic",
                seed=5,
                propagation=MULTISLICE_MFP,
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = _image_tilts(series(), ["cuda:0"], n, _scatter_tilt)
        got = _image_tilts(series(), devices, n, _scatter_tilt)
    for (a, _), (b, _) in zip(got, want, strict=True):
        assert torch.equal(a, b)
