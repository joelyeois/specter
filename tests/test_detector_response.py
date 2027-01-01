"""A camera given by its own MTF and DQE(0), and names no camera answers to."""

from __future__ import annotations

import pytest
import torch

from specter.detectors import (
    DetectorResponse,
    detector_mtf,
    dqe0_for_detector,
    k3_300kv,
)
from specter.detectors._catalogue import _K3_FREQ
from specter.imaging import CTF, Exposure, Image

N, PX, DOSE = 64, 1.5, 40.0


@pytest.fixture
def image() -> Image:
    gen = torch.Generator().manual_seed(0)
    array = 1.0 + 0.1 * torch.randn(2, N, N, generator=gen)
    return Image(array, PX, N, N, torch.arange(2))


def _exposure() -> Exposure:
    return Exposure(torch.full((2,), DOSE))


def test_from_table_reproduces_the_bundled_curve(image: Image) -> None:
    """K3's own table, through the public route, images as the preset does."""
    _, values = k3_300kv(N, 1.0, return1d=True)
    camera = DetectorResponse.from_table(_K3_FREQ, values)
    got = image.detect(_exposure(), detector=camera, noise=None).array
    want = image.detect(_exposure(), detector="k3_300kv", noise=None).array
    plain = image.detect(_exposure(), noise=None).array
    # Past the table's last frequency (the corners, beyond Nyquist) the preset
    # extrapolates and this holds the end value.
    k = torch.fft.fftfreq(N)
    inside = torch.sqrt(k[:, None] ** 2 + k[None] ** 2) <= 0.5
    spectra = [torch.fft.fft2(a)[:, inside] for a in (got, want, plain)]
    error = (spectra[0] - spectra[1]).abs().max()
    assert error < 1e-4 * (spectra[2] - spectra[1]).abs().max()


def test_dqe0_thins_the_counts_and_mtf_conserves_them(image: Image) -> None:
    camera = DetectorResponse(torch.sinc, dqe0=0.8)
    got = image.detect(_exposure(), detector=camera, noise=None).array
    plain = image.detect(_exposure(), noise=None).array
    torch.testing.assert_close(got.mean((1, 2)), 0.8 * plain.mean((1, 2)))
    noisy = image.detect(_exposure(), detector=camera, seed=0).array
    assert noisy.mean().item() == pytest.approx(0.8 * DOSE * PX**2, rel=0.01)


def test_the_mtf_is_read_at_the_physical_pixel() -> None:
    """Binned twofold, the image's Nyquist is half the detector's."""
    mtf = detector_mtf(DetectorResponse(torch.sinc), N, 2.0, physical_pixel_size=1.0)
    assert mtf is not None
    assert mtf[0, N // 2].item() == pytest.approx(torch.sinc(torch.tensor(0.25)).item())


def test_gradients_reach_the_mtf_and_the_image(image: Image) -> None:
    width = torch.tensor(1.0, requires_grad=True)
    camera = DetectorResponse(lambda f: torch.exp(-width * f**2))

    def loss(w: float) -> torch.Tensor:
        fixed = DetectorResponse(lambda f: torch.exp(-w * f**2))
        out = image.detect(_exposure(), detector=fixed, noise=None).array
        return out.double().square().mean()

    out = image.detect(_exposure(), detector=camera, noise=None).array
    out.double().square().mean().backward()
    assert width.grad is not None
    h = 0.05
    slope = (loss(1.0 + h) - loss(1.0 - h)) / (2 * h)
    assert width.grad.item() == pytest.approx(slope.item(), rel=0.02)


def test_bad_responses_are_refused() -> None:
    # sqrt(DQE(k)) not divided by DQE(0): the efficiency left inside the MTF.
    with pytest.raises(ValueError, match="1 at zero frequency"):
        DetectorResponse(lambda f: 0.92**0.5 * torch.sinc(f))
    with pytest.raises(ValueError, match="shape"):
        DetectorResponse(lambda f: torch.ones(()))
    with pytest.raises(TypeError, match="from_table"):
        DetectorResponse(torch.ones(N, N))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dqe0"):
        DetectorResponse(dqe0=1.2)
    with pytest.raises(ValueError, match="increasing"):
        DetectorResponse.from_table([0.5, 0.0], [0.6, 1.0])


def test_an_unknown_detector_name_raises(image: Image) -> None:
    with pytest.raises(ValueError, match="unknown detector 'mycam'.*k3_300kv"):
        image.detect(_exposure(), detector="mycam")
    with pytest.raises(ValueError, match="unknown detector"):
        dqe0_for_detector("mycam")
    for none in (None, "none"):
        assert detector_mtf(none, N, PX) is None
        assert dqe0_for_detector(none) == 1.0


def test_an_unknown_ctf_term_raises() -> None:
    ctf = CTF.from_values(1e4, n=2)
    with pytest.raises(ValueError, match="defocus_u"):
        CTF({**ctf.params, "defocus_u": torch.zeros(2)})
    CTF({**ctf.params, "bfactor": torch.zeros(2), "pre_exposure": torch.zeros(2)})
