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
    back_project,
    detected_dose_from_noise,
    filler_from_contrast,
    fit_loss_law,
    read_defocus,
    read_mdoc,
    slab_thickness,
    specimen_contrast,
)
from specter.pipelines import run_match_tilt_dataset, run_match_tiltseries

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
    return _series(tmp_path, "s", THICKNESS, TILTS)


def _series(
    tmp_path: Path, name: str, thickness: float, tilts: list[float]
) -> dict[str, str]:
    rng = np.random.default_rng(0)
    images = []
    for tilt in sorted(tilts):
        passed = np.exp(-thickness / LENGTH / np.cos(np.radians(tilt)))
        images.append(GAIN * rng.poisson(INCIDENT * passed * PIXEL**2, (512, 512)))
    mdoc = [f"PixelSpacing = {PIXEL}", "Voltage = 300", ""]
    for i, tilt in enumerate(tilts):
        mdoc += [
            f"[ZValue = {i}]",
            f"TiltAngle = {tilt + 0.004}",
            "ExposureDose = 3.0",
            f"CountsPerElectron = {GAIN}",
            "TargetDefocus = -3",
            "NumSubFrames = 8",
        ]
    (tmp_path / f"{name}.mdoc").write_text("\n".join(mdoc))
    np.savetxt(tmp_path / f"{name}.rawtlt", sorted(tilts))
    return {
        "stack_path": _write(tmp_path / f"{name}.st", np.stack(images), PIXEL),
        "mdoc_path": str(tmp_path / f"{name}.mdoc"),
        "tilt_path": str(tmp_path / f"{name}.rawtlt"),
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


def test_a_bright_surface_layer_is_not_the_slab() -> None:
    """A dilute specimen with particles gathered at one of its faces."""
    from scipy.ndimage import gaussian_filter

    voxel, depth = 10.0, 1100.0
    rng = np.random.default_rng(4)
    shape = (184, 288, 288)
    z = np.arange(shape[0])[:, None, None] - 92.0
    texture = gaussian_filter(rng.standard_normal(shape), 3.0)
    strength = 0.4 * (np.abs(z) * voxel < depth / 2) + 0.8 * (np.abs(z + 45.0) < 8)
    volume = rng.standard_normal(shape) + strength * texture / texture.std()
    slab = slab_thickness(volume.astype(np.float32), voxel)
    assert slab is not None
    assert slab.thickness == pytest.approx(depth, rel=0.1)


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


def test_defocus_files(tmp_path: Path) -> None:
    imod = tmp_path / "a.defocus"
    imod.write_text("1\t1\t-2.0\t-2.0\t3200\t2\n2\t2\t0.0\t0.0\t3100\n")
    assert read_defocus(str(imod)) == pytest.approx([32000.0, 31000.0])
    aretomo = tmp_path / "a_CTF.txt"
    aretomo.write_text("# Columns: ...\n1 30000.0 29000.0 10.0 0.0 0.1 9.0 1\n")
    assert read_defocus(str(aretomo)) == pytest.approx([29500.0])
    (tmp_path / "empty.txt").write_text("# nothing\n")
    with pytest.raises(ValueError, match="no defocus"):
        read_defocus(str(tmp_path / "empty.txt"))


def test_a_dataset_is_spanned_not_copied(tmp_path: Path) -> None:
    """Each pair of configs keeps one series' tilts, and thickness and defocus
    stay within what was measured."""
    recorded = {"thin": (900.0, TILTS[:7]), "thick": (2200.0, TILTS)}
    for name, (thickness, tilts) in recorded.items():
        _series(tmp_path, name, thickness, tilts)
        focus = 2000 if name == "thin" else 3500
        (tmp_path / f"{name}.defocus").write_text(f"1 1 0.0 0.0 {focus} 2\n")
    _series(tmp_path, "broken", 900.0, TILTS)  # has no defocus file
    config = TiltSeriesMatchConfig(
        stack_path=str(tmp_path / "{name}.st"),
        mdoc_path=str(tmp_path / "{name}.mdoc"),
        tilt_path=str(tmp_path / "{name}.rawtlt"),
        defocus_path=str(tmp_path / "{name}.defocus"),
        output_dir=str(tmp_path / "out"),
        n_tomograms=6,
        seed=3,
    )
    result = run_match_tilt_dataset(config)
    assert set(result.series) == {"thin", "thick"}
    assert "defocus_path" in result.failed["broken"]

    measured = [r.thickness for r in result.series.values()]
    used, thicknesses = [], []
    for where, source, thickness, defocus in result.draws:
        tilts = load_config(f"{where}/matched_tiltseries.toml", TiltSeriesConfig)
        tomogram = load_config(f"{where}/matched_tomogram.toml", TomogramConfig)
        assert tilts.tilt_angles == pytest.approx(recorded[source][1], abs=0.01)
        assert min(measured) <= thickness <= max(measured)
        assert 20000.0 <= tilts.defocus == round(defocus, 1) <= 35000.0
        assert tomogram.target_shape[0] * tomogram.voxel_size == pytest.approx(
            thickness, abs=2 * tomogram.voxel_size
        )
        used.append(source)
        thicknesses.append(thickness)
    assert used.count("thin") == used.count("thick") == 3  # all in turn
    assert len(set(thicknesses)) == 6
    script = Path(result.script).read_text()
    assert script.count("specter simulate tiltseries") == 6
    again = run_match_tilt_dataset(config)
    assert again.draws == result.draws


def test_target_copies_follow_each_target(tmp_path: Path) -> None:
    from specter.pipelines._match_tiltseries import _targets

    config = TiltSeriesMatchConfig(
        stack_path="x", targets="4UG0:250, 4V59,/data/a.cif:7", target_copies=40
    )
    assert _targets(config) == [("4UG0", 250), ("4V59", 40), ("/data/a.cif", 7)]


def test_every_path_of_a_dataset_needs_the_name(tmp_path: Path) -> None:
    config = TiltSeriesMatchConfig(
        stack_path=str(tmp_path / "{name}.st"), mdoc_path=str(tmp_path / "one.mdoc")
    )
    with pytest.raises(ValueError, match="mdoc_path needs {name} too"):
        run_match_tilt_dataset(config)


def _textured_slab(slope: float, strength: float) -> np.ndarray:
    """Noise everywhere, and band-limited texture inside a slab, at 10 A voxels."""
    rng = np.random.default_rng(6)
    shape = (200, 240, 240)
    ky, kx = np.fft.fftfreq(240, 10.0)[:, None], np.fft.rfftfreq(240, 10.0)[None]
    k = np.hypot(ky, kx)
    band = (k > 1 / 200.0) & (k < 1 / 120.0)

    def in_band(x: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(x) * band, s=shape[1:])

    noise, texture = rng.standard_normal(shape), in_band(rng.standard_normal(shape))
    texture *= in_band(noise).std() / texture.std()
    z = np.arange(shape[0])[:, None, None] - 100.0
    x = np.arange(shape[2])[None, None, :] - 120.0
    inside = np.abs(z - slope * x) < 50.0 * np.sqrt(1 + slope**2)
    return (noise + np.sqrt(strength) * inside * texture).astype(np.float32)


@pytest.mark.parametrize("slope", [0.0, 0.12])
def test_contrast_is_the_specimens_variance_in_units_of_the_noise(slope: float) -> None:
    volume = _textured_slab(slope, strength=2.0)
    slab = slab_thickness(volume, 10.0)
    assert slab is not None
    contrast = specimen_contrast(volume, 10.0, slab)
    assert contrast == pytest.approx(2.0, rel=0.12)
    # One number whatever the filter, since it multiplies noise and specimen alike.
    k = np.hypot(np.fft.fftfreq(240)[:, None], np.fft.rfftfreq(240)[None])
    ramped = np.fft.irfft2(np.fft.rfft2(volume) * k, s=(240, 240)).astype(np.float32)
    assert specimen_contrast(ramped, 10.0, slab) == pytest.approx(contrast, rel=0.05)


def test_contrast_without_a_slab() -> None:
    assert specimen_contrast(_textured_slab(0.0, 2.0), 10.0) == pytest.approx(
        2.0, rel=0.12
    )
    assert specimen_contrast(np.zeros((20, 60, 60), np.float32), 10.0) is None


def test_back_projection_puts_a_point_where_it_was() -> None:
    n, x0, z0 = 64, 9, -6
    angles = np.arange(-60.0, 61.0, 3.0)
    stack = np.ones((len(angles), n, n), np.float32)
    for image, a in zip(stack, np.radians(angles), strict=True):
        u = n / 2 + x0 * np.cos(a) + z0 * np.sin(a)
        image[20] += np.exp(-((np.arange(n) - u) ** 2) / 2)
    volume = back_project(stack, angles, 5.0, 5.0, 200.0).numpy()
    z, y, x = np.unravel_index(volume.argmax(), volume.shape)
    assert (y, x) == (20, n // 2 + x0)
    assert abs(z - (volume.shape[0] // 2 + z0)) <= 1


def test_filler_is_read_between_the_trials() -> None:
    curve = [(0.0, 0.2), (0.1, 1.2), (0.3, 3.2), (1.0, 2.8)]
    assert filler_from_contrast(0.7, 1.2, curve, at=0.1) == pytest.approx(0.05)
    # Conditions that double every contrast leave the filler as it was.
    assert filler_from_contrast(1.4, 2.4, curve, at=0.1) == pytest.approx(0.05)
    assert filler_from_contrast(0.1, 1.2, curve, at=0.1) == 0.0
    assert filler_from_contrast(2.2, 1.2, curve, at=0.1) == pytest.approx(0.2)


def test_filler_is_not_read_where_a_packed_specimen_looks_the_same() -> None:
    curve = [(0.0, 0.2), (0.1, 1.2), (0.3, 3.2), (1.0, 2.8)]
    for contrast in (2.7, 3.2, 9.0):
        assert filler_from_contrast(contrast, 1.2, curve, at=0.1) is None


def test_measured_crowding_reaches_the_configs(
    series: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trials are stood in for by a line; everything around them is real."""
    from specter.pipelines import _match_tiltseries as pipeline

    monkeypatch.setattr(
        pipeline, "_trial_contrast", lambda c, base, filler, *_: 100.0 * filler
    )
    series["tomogram_path"] = _write(tmp_path / "s.mrc", _textured_slab(0.0, 2.0), 10.0)
    config = TiltSeriesMatchConfig(
        **series, detector_model="k2_300kv", measure_crowding=True, device="cpu"
    )
    report = run_match_tiltseries(config)
    assert report.contrast is not None
    assert report.filler == pytest.approx(report.contrast / 100.0, abs=1e-3)
    tomogram = load_config(report.tomogram_config, TomogramConfig)
    assert tomogram.filler_occupancy_fraction == report.filler
    assert (
        "--measure_crowding"
        not in Path(report.tomogram_config).with_name("match_report.md").read_text()
    )


def test_crowding_needs_a_tomogram(series: dict[str, str]) -> None:
    config = TiltSeriesMatchConfig(**series, measure_crowding=True, device="cpu")
    with pytest.raises(ValueError, match="needs --tomogram_path"):
        run_match_tiltseries(config)


def test_the_protein_mean_free_path_can_be_set(series: dict[str, str]) -> None:
    default = run_match_tiltseries(TiltSeriesMatchConfig(**series, device="cpu"))
    config = TiltSeriesMatchConfig(
        **series, device="cpu", inelastic_mfp_specimen=2050.0
    )
    report = run_match_tiltseries(config)
    written = load_config(report.tiltseries_config, TiltSeriesConfig)
    assert written.inelastic_mfp_specimen == report.protein_mfp == 2050.0
    assert default.protein_mfp == pytest.approx(2460.0)
    # A specimen that absorbs more needs less of itself to explain the losses.
    assert report.thickness < default.thickness
