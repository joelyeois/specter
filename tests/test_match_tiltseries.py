"""`specter match tiltseries`: the measurements on images whose answer is known, and the configs they produce."""

from __future__ import annotations

import tomllib
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from specter.config import (
    TiltSeriesConfig,
    TiltSeriesMatchConfig,
    TomogramConfig,
    load_config,
    validate_config,
)
from specter.match import (
    detected_dose_from_noise,
    fit_loss_law,
    read_mdoc,
    slab_thickness,
)
from specter.pipelines import run_match_tiltseries

PIXEL = 3.0
GAIN = 17.0  # image units per electron
LENGTH = 3460.0  # attenuation length of the packed specimen at 300 kV, A
THICKNESS = 1500.0
INCIDENT = 1.6
#: Acquisition order; the stack is written sorted, as IMOD keeps it.
TILTS = [0.0, 6.0, -6.0, 12.0, -12.0, 24.0, -24.0, 36.0, -36.0, 48.0, -48.0]


def _write(path: Path, data: np.ndarray, voxel: float) -> str:
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data.astype(np.float32))
        mrc.voxel_size = voxel
    return str(path)


@pytest.fixture
def series(tmp_path: Path) -> dict[str, str]:
    """A counted series of a 150 nm slab whose .mdoc overstates the dose."""
    rng = np.random.default_rng(0)
    images = []
    for tilt in sorted(TILTS):
        passed = np.exp(-THICKNESS / LENGTH / np.cos(np.radians(tilt)))
        images.append(GAIN * rng.poisson(INCIDENT * passed * PIXEL**2, (512, 512)))
    mdoc = [f"PixelSpacing = {PIXEL}", "Voltage = 300", ""]
    for i, tilt in enumerate(TILTS):
        mdoc += [
            f"[ZValue = {i}]",
            f"TiltAngle = {tilt + 0.004}",
            "ExposureDose = 3.0",
            f"CountsPerElectron = {GAIN}",
            "TargetDefocus = -3",
            "NumSubFrames = 8",
        ]
    (tmp_path / "s.mdoc").write_text("\n".join(mdoc))
    np.savetxt(tmp_path / "s.rawtlt", sorted(TILTS))
    return {
        "stack_path": _write(tmp_path / "s.st", np.stack(images), PIXEL),
        "mdoc_path": str(tmp_path / "s.mdoc"),
        "tilt_path": str(tmp_path / "s.rawtlt"),
        "output_dir": str(tmp_path / "out"),
    }


def test_noise_reads_the_detected_dose_whatever_the_units() -> None:
    rng = np.random.default_rng(1)
    image = 41.0 * rng.poisson(0.7 * PIXEL**2, (768, 768))
    dose, flatness = detected_dose_from_noise(image, PIXEL)
    assert dose == pytest.approx(0.7, rel=0.03)
    assert flatness == pytest.approx(1.0, abs=0.03)


def test_a_smoothed_image_is_recognised() -> None:
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(1)
    image = gaussian_filter(rng.poisson(6.0, (768, 768)).astype(float), 0.6)
    assert detected_dose_from_noise(image, PIXEL)[1] < 0.85


def test_loss_law_is_recovered() -> None:
    tilts = np.arange(-50.0, 51.0, 4.0)
    counts = 1.3 * np.exp(-0.6 / np.cos(np.radians(tilts - 4.0)))
    law = fit_loss_law(tilts, counts)
    assert law.unattenuated == pytest.approx(1.3, rel=0.03)
    assert law.path == pytest.approx(0.6, rel=0.05)
    assert law.offset == pytest.approx(4.0, abs=0.5)


@pytest.mark.parametrize("slope", [0.0, 0.12])
def test_slab_thickness_is_along_the_normal(slope: float) -> None:
    from scipy.ndimage import gaussian_filter

    voxel, depth = 13.0, 1300.0
    rng = np.random.default_rng(2)
    shape = (240, 288, 288)
    z = np.arange(shape[0])[:, None, None] - 120.0
    x = np.arange(shape[2])[None, None, :] - 144.0
    inside = np.abs(z - slope * x) * voxel < depth / 2 * np.sqrt(1 + slope**2)
    texture = gaussian_filter(rng.standard_normal(shape), 3.0)
    volume = rng.standard_normal(shape) + 4.0 * inside * texture / texture.std()
    slab = slab_thickness(volume.astype(np.float32), voxel)
    assert slab is not None
    assert slab.thickness == pytest.approx(depth, rel=0.1)
    assert slab.inclination == pytest.approx(np.degrees(np.arctan(slope)), abs=1.5)


def test_noise_alone_is_not_a_slab() -> None:
    noise = np.random.default_rng(3).standard_normal((120, 144, 144))
    assert slab_thickness(noise.astype(np.float32), 13.0) is None


def test_mdoc_header_and_images(series: dict[str, str]) -> None:
    mdoc = read_mdoc(series["mdoc_path"])
    assert mdoc.value("Voltage") == 300.0
    assert len(mdoc.images) == len(TILTS)
    assert mdoc.floats("Missing") is None


def test_matched_configs_load_and_hold_what_was_recorded(
    series: dict[str, str],
) -> None:
    report = run_match_tiltseries(
        TiltSeriesMatchConfig(**series, thickness=THICKNESS, defocus=26000.0)
    )
    assert report.dose == pytest.approx(INCIDENT, rel=0.03)
    # Not the .mdoc's 3.0, and the report says so.
    assert any("records 3.00" in w for w in report.warnings)
    tilts = load_config(report.tiltseries_config, TiltSeriesConfig)
    tomogram = load_config(report.tomogram_config, TomogramConfig)
    validate_config(tomogram)
    assert tilts.tilt_angles == pytest.approx(TILTS, abs=0.01)
    assert tilts.dose_per_tilt == pytest.approx(report.dose, abs=1e-3)
    assert tilts.defocus == 26000.0
    assert tilts.n_frames == 8
    assert tomogram.voxel_size == tilts.voxel_size == 2 * PIXEL
    assert tomogram.target_shape[0] * tomogram.voxel_size == pytest.approx(
        THICKNESS, abs=2 * tomogram.voxel_size
    )
    assert tomogram.max_tilt_angle == 48.0
    out = Path(series["output_dir"])
    assert (out / "match_report.md").exists() and (out / "match_report.png").exists()


def test_a_wrong_gain_is_caught_by_the_noise(series: dict[str, str]) -> None:
    report = run_match_tiltseries(
        TiltSeriesMatchConfig(
            **series, thickness=THICKNESS, counts_per_electron=GAIN / 2
        )
    )
    assert report.dose == pytest.approx(INCIDENT, rel=0.05)
    assert any("look wrong" in w for w in report.warnings)


def test_without_a_tomogram_the_losses_bound_the_thickness(
    series: dict[str, str],
) -> None:
    report = run_match_tiltseries(TiltSeriesMatchConfig(**series))
    assert report.thickness == pytest.approx(THICKNESS, rel=0.15)
    assert any("upper bound" in w for w in report.warnings)
    assert report.defocus == 30000.0  # the .mdoc's target, with a warning


def test_a_stack_without_its_own_angles_must_match_the_mdoc(
    series: dict[str, str],
) -> None:
    np.savetxt(series["tilt_path"], [t + 3.0 for t in sorted(TILTS)])
    with pytest.raises(ValueError, match="one to one"):
        run_match_tiltseries(TiltSeriesMatchConfig(**series, thickness=THICKNESS))


def test_excluded_filler_species_are_left_out() -> None:
    from specter.pipelines import build_tomogram_generator
    from specter.specimen._filler_tables import CRYOETSIM_RIBOSOME_CODES

    def codes(exclude: str | None) -> set[str]:
        generator = build_tomogram_generator(
            TomogramConfig(
                filler_from_cryoetsim=True, filler_table_exclude=exclude, device="cpu"
            )
        )
        return {spec.pdb_source for spec in generator.protein_specs}

    every = codes(None)
    assert set(CRYOETSIM_RIBOSOME_CODES) <= every
    assert every - codes(" 4ujd, 1I94") == {"4UJD", "1I94"}


def test_inline_tables_survive_the_toml_writer() -> None:
    from specter.match import dumps_toml

    targets = [{"pdb_source": "4UG0", "n_copies": 3}]
    text = dumps_toml({"targets": {"targets": targets}})
    assert tomllib.loads(text)["targets"]["targets"] == targets
