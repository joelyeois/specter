"""
Tests for the CryoSPARC ``.cs`` -> RELION ``.star`` metadata converter.

Values in the fake dataset below are deterministic (not sampled) so that
every unit/sign conversion can be asserted against a hand-computed number.
"""

import math
import os

import numpy as np
import pytest
import roma
import starfile
import torch

from specter.io import _convert, convert_csfile_to_starfile


def fake_dataset(**overrides) -> type:
    """
    A stand-in for ``cryosparc.dataset.Dataset`` with three particles and
    fully deterministic values. ``overrides`` replace individual columns.
    """
    n = 3
    dtype = np.float32
    columns = {
        "uid": np.arange(n, dtype=np.uint64),
        "blob/path": np.array(["J1/particles.mrcs"] * n),
        "blob/idx": np.array([0, 1, 2], dtype=np.int64),
        "blob/shape": np.array([[128, 128]] * n, dtype=np.int64),
        # 2 px shift at 1.5 A/px -> 3.0 A
        "alignments3D/shift": np.array([[2.0, -2.0]] * n, dtype=dtype),
        "alignments3D/psize_A": np.full(n, 1.5, dtype=dtype),
        "alignments3D/pose": np.array([[0.1, 0.2, 0.3]] * n, dtype=dtype),
        "alignments3D/split": np.array([0, 1, 0], dtype=np.int64),
        "alignments3D/alpha": np.full(n, 0.75, dtype=dtype),
        "ctf/cs_mm": np.full(n, 2.7, dtype=dtype),
        "ctf/accel_kv": np.full(n, 300.0, dtype=dtype),
        "ctf/amp_contrast": np.full(n, 0.1, dtype=dtype),
        "ctf/df1_A": np.full(n, 10000.0, dtype=dtype),
        "ctf/df2_A": np.full(n, 9800.0, dtype=dtype),
        "ctf/df_angle_rad": np.full(n, math.pi / 4, dtype=dtype),
        "ctf/phase_shift_rad": np.full(n, math.pi / 2, dtype=dtype),
        "ctf/tilt_A": np.zeros((n, 2), dtype=dtype),
        "ctf/shift_A": np.zeros((n, 2), dtype=dtype),
        "ctf/trefoil_A": np.zeros((n, 2), dtype=dtype),
        "ctf/tetra_A": np.zeros((n, 4), dtype=dtype),
        "ctf/anisomag": np.zeros((n, 4), dtype=dtype),
    }
    columns.update(overrides)

    class FakeDataset(dict):
        @classmethod
        def load(cls, csfile_path: str) -> "FakeDataset":
            return cls(columns)

    return FakeDataset


@pytest.fixture(autouse=True)
def _patch_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_convert, "Dataset", fake_dataset())


def _convert_and_read(tmp_path, **overrides):
    """Convert a fake dataset and read the two blocks back off disk."""
    if overrides:
        import specter.io._convert as mod

        mod.Dataset = fake_dataset(**overrides)
    out = tmp_path / "out.star"
    convert_csfile_to_starfile("fake.cs", str(out))
    data = starfile.read(str(out))
    return data["optics"], data["particles"]


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        # blob/idx is 0-based; RELION's idx@stack is 1-based.
        (
            "rlnImageName",
            [
                "000001@J1/particles.mrcs",
                "000002@J1/particles.mrcs",
                "000003@J1/particles.mrcs",
            ],
        ),
        # alignments3D/split is 0/1; rlnRandomSubset is 1/2.
        ("rlnRandomSubset", [1, 2, 1]),
        ("rlnDefocusAngle", pytest.approx(45.0, abs=1e-4)),
        ("rlnPhaseShift", pytest.approx(90.0, abs=1e-4)),
        # Defocus passes through in Angstrom.
        ("rlnDefocusU", pytest.approx(10000.0)),
        ("rlnDefocusV", pytest.approx(9800.0)),
        # 2 px * 1.5 A/px = 3.0 A, no negation.
        ("rlnOriginXAngst", pytest.approx(3.0)),
        ("rlnOriginYAngst", pytest.approx(-3.0)),
        ("rlnCtfScalefactor", pytest.approx(0.75)),
    ],
    ids=[
        "image_name_one_based_index_at_path",
        "random_subset_one_based",
        "defocus_angle_degrees",
        "phase_shift_degrees",
        "defocus_u_angstrom",
        "defocus_v_angstrom",
        "origin_x_angstrom_no_sign_flip",
        "origin_y_angstrom_no_sign_flip",
        "ctf_scalefactor_from_alignments_alpha",
    ],
)
def test_particle_column_conversion(tmp_path, column, expected) -> None:
    _, particles = _convert_and_read(tmp_path)

    if isinstance(expected, list):
        assert list(particles[column]) == expected
    else:
        assert particles[column].to_numpy() == expected


def test_origins_fold_in_beam_shift(tmp_path) -> None:
    _, particles = _convert_and_read(
        tmp_path, **{"ctf/shift_A": np.full((3, 2), 0.5, dtype=np.float32)}
    )

    # RELION has no beam-shift column; an image shift and an origin offset
    # are the same operation, so it folds in losslessly.
    assert particles["rlnOriginXAngst"].to_numpy() == pytest.approx(2.5)
    assert particles["rlnOriginYAngst"].to_numpy() == pytest.approx(-3.5)


def test_beam_tilt_converted_to_milliradians(tmp_path) -> None:
    cs_angstrom = 2.7 * 1e7
    tilt_a = np.zeros((3, 2), dtype=np.float32)
    tilt_a[:, 0] = 0.5 * cs_angstrom  # arcsin(0.5) = pi/6 rad
    optics, _ = _convert_and_read(tmp_path, **{"ctf/tilt_A": tilt_a})

    # RELION's sign is the opposite of CryoSPARC's.
    expected_mrad = -math.asin(0.5) * 1e3
    assert optics["rlnBeamTiltX"].to_numpy() == pytest.approx(expected_mrad, rel=1e-5)
    assert optics["rlnBeamTiltY"].to_numpy() == pytest.approx(0.0, abs=1e-9)


def test_optics_block_holds_one_row_for_uniform_particles(tmp_path) -> None:
    optics, particles = _convert_and_read(tmp_path)

    assert len(optics) == 1
    assert optics["rlnVoltage"].iloc[0] == pytest.approx(300.0)
    # Cs is millimetres in both formats -- no conversion.
    assert optics["rlnSphericalAberration"].iloc[0] == pytest.approx(2.7)
    assert optics["rlnAmplitudeContrast"].iloc[0] == pytest.approx(0.1)
    assert optics["rlnImagePixelSize"].iloc[0] == pytest.approx(1.5)
    assert optics["rlnImageSize"].iloc[0] == 128
    assert optics["rlnImageDimensionality"].iloc[0] == 2
    assert list(particles["rlnOpticsGroup"]) == [1, 1, 1]


def test_optics_block_splits_on_differing_pixel_size(tmp_path) -> None:
    psize = np.array([1.5, 1.5, 2.0], dtype=np.float32)
    optics, particles = _convert_and_read(tmp_path, **{"alignments3D/psize_A": psize})

    assert len(optics) == 2
    assert list(particles["rlnOpticsGroup"]) == [1, 1, 2]


def test_identity_anisomag_writes_no_magnification_columns(tmp_path) -> None:
    optics, _ = _convert_and_read(tmp_path)

    # ctf/anisomag is stored as a deviation from identity, so all-zero
    # means no anisotropy and the columns are omitted entirely.
    assert "rlnMagMat00" not in optics.columns


def test_anisomag_written_as_absolute_matrix(tmp_path) -> None:
    aniso = np.tile(np.array([0.02, 0.01, -0.01, 0.03], dtype=np.float32), (3, 1))
    optics, _ = _convert_and_read(tmp_path, **{"ctf/anisomag": aniso})

    # CryoSPARC stores M - I in Fourier space; RELION stores absolute M,
    # also in Fourier space. So the conversion is + I and nothing else --
    # no inverse, no transpose.
    assert optics["rlnMagMat00"].iloc[0] == pytest.approx(1.02)
    assert optics["rlnMagMat01"].iloc[0] == pytest.approx(0.01)
    assert optics["rlnMagMat10"].iloc[0] == pytest.approx(-0.01)
    assert optics["rlnMagMat11"].iloc[0] == pytest.approx(1.03)


def test_anisomag_is_not_folded_into_origins(tmp_path) -> None:
    aniso = np.tile(np.array([0.02, 0.01, -0.01, 0.03], dtype=np.float32), (3, 1))
    _, particles = _convert_and_read(tmp_path, **{"ctf/anisomag": aniso})

    # The matrix travels in the optics block, so applying it to the shifts
    # here as well would make RELION count it twice.
    assert particles["rlnOriginXAngst"].to_numpy() == pytest.approx(3.0)
    assert particles["rlnOriginYAngst"].to_numpy() == pytest.approx(-3.0)


def _relion_phase(optics, k: np.ndarray, phi: np.ndarray) -> tuple:
    """
    RELION 5.0.1's aberration phases for one optics group, even and odd.

    Written from its source: `Zernike::Z_cart`, the index orders of
    `evenIndexToMN` and `oddIndexToMN`, and `TiltHelper::insertTilt`, which
    adds the beam tilt to the odd coefficients.
    """
    radial = {
        (0, 0): 1 + 0 * k,
        (2, 0): 2 * k**2 - 1,
        (2, 2): k**2,
        (4, 0): 6 * k**4 - 6 * k**2 + 1,
        (4, 2): 4 * k**4 - 3 * k**2,
        (4, 4): k**4,
        (1, 1): k,
        (3, 1): 3 * k**3 - 2 * k,
        (3, 3): k**3,
    }

    def z(n: int, m: int) -> np.ndarray:
        turn = np.cos(m * phi) if m >= 0 else np.sin(-m * phi)
        return radial[n, abs(m)] * turn

    def vector(name: str, size: int) -> np.ndarray:
        text = optics.get(name, "[" + ",".join("0" * size) + "]")
        return np.array([float(v) for v in str(text).strip("[]").split(",")])

    even = vector("rlnEvenZernike", 9)
    odd = vector("rlnOddZernike", 6)
    volts = optics["rlnVoltage"] * 1e3
    wavelength = 12.2643247 / math.sqrt(volts * (1 + volts * 0.978466e-6))
    scale = optics["rlnSphericalAberration"] * 20000 * wavelength**2 * math.pi
    for tilt, first, third in (("X", 1, 4), ("Y", 0, 3)):
        term = -scale * optics[f"rlnBeamTilt{tilt}"] / 3
        odd[first] += 2 * term
        odd[third] += term
    order = [(0, 0), (2, -2), (2, 0), (2, 2)]
    order += [(4, -4), (4, -2), (4, 0), (4, 2), (4, 4)]
    third = [(1, -1), (1, 1), (3, -3), (3, -1), (3, 1), (3, 3)]
    return (
        sum(c * z(*nm) for c, nm in zip(even, order, strict=True)),
        sum(c * z(*nm) for c, nm in zip(odd, third, strict=True)),
    )


def test_higher_order_aberrations_give_relion_the_same_phase(tmp_path) -> None:
    """
    Beam tilt, trefoil and tetrafoil, read by RELION's rules from the optics
    block, act on an image as specter's own aberration functions do for the
    same .cs values. RELION multiplies the image's transform by
    ``exp(+i odd)`` and specter by ``exp(-i chi)``, so the odd phases are
    opposite; the even ones add to the same CTF phase.
    """
    import torch

    from specter.aberrations import _functions as fn
    from specter.io._cryosparc import _load_csfile_parameters

    values = {
        "ctf/tilt_A": np.array([[900.0, -400.0]] * 3, dtype=np.float32),
        "ctf/trefoil_A": np.array([[300.0, -150.0]] * 3, dtype=np.float32),
        "ctf/tetra_A": np.array([[3e4, -2e4, 1e4, 1.5e4]] * 3, dtype=np.float32),
    }
    optics, particles = _convert_and_read(tmp_path, **values)
    assert len(optics) == 1
    assert "rlnBeamTiltX" not in particles.columns  # RELION ignores it there

    f = np.fft.fftfreq(64, 1.5)
    y, x = np.meshgrid(f, f, indexing="ij")
    k, phi = np.hypot(x, y), np.arctan2(y, x)
    even, odd = _relion_phase(optics.iloc[0], k, phi)

    import specter.io._cryosparc as reader

    reader_dataset = reader.Dataset
    reader.Dataset = fake_dataset(**values)
    try:
        ctf = _load_csfile_parameters("fake.cs", "quaternion")[5]
    finally:
        reader.Dataset = reader_dataset
    ky, kx, kt = torch.tensor(y), torch.tensor(x), torch.tensor(k)
    radian = torch.arctan2(kx, ky)  # as Aberration measures it
    wavelength = 12.2643247 / math.sqrt(3e5 * (1 + 3e5 * 0.978466e-6))
    term = {name: value[0].double() for name, value in ctf.items()}
    tetrafoil = fn.tetrafoil(kt, radian, *(term[f"tetrafoil{i}"] for i in range(1, 5)))
    expected_odd = fn.beamtilt(
        kt**2, ky, kx, wavelength, term["cs"], term["tiltx"], term["tilty"]
    ) + fn.trefoil(kt, radian, term["trefoil1"], term["trefoil2"])
    for got, want in ((even, tetrafoil.numpy()), (odd, -expected_odd.numpy())):
        assert np.abs(want).max() > 0.05
        np.testing.assert_allclose(got, want, atol=1e-4 * np.abs(want).max())


def test_exposure_groups_stay_apart_even_with_equal_values(tmp_path) -> None:
    groups = np.array([4, 9, 4])
    optics, particles = _convert_and_read(tmp_path, **{"ctf/exp_group_id": groups})
    assert len(optics) == 2 and "exposure" not in optics.columns
    assert particles["rlnOpticsGroup"].tolist() == [1, 2, 1]
    assert "specterExposureGroup" not in particles.columns


def test_particles_with_different_tilt_fall_into_different_optics_groups(
    tmp_path,
) -> None:
    tilt = np.array([[900.0, 0.0], [900.0, 0.0], [-900.0, 0.0]], dtype=np.float32)
    optics, particles = _convert_and_read(tmp_path, **{"ctf/tilt_A": tilt})
    assert len(optics) == 2
    assert particles["rlnOpticsGroup"].tolist() == [1, 1, 2]


def test_beam_tilt_survives_conversion_and_reading_back(tmp_path) -> None:
    """The writer and the reader flip the sign alike: .cs to .star to specter."""
    from specter.io import extract_parameters_from_starfile

    tilt_a = np.array([[900.0, -400.0]] * 3, dtype=np.float32)
    _convert_and_read(tmp_path, **{"ctf/tilt_A": tilt_a})
    ctf = extract_parameters_from_starfile(
        str(next(tmp_path.glob("*.star")))
    ).ctf_params
    expected = np.arcsin(tilt_a[0] / 2.7e7)
    assert float(ctf["tiltx"][0]) == pytest.approx(expected[0], abs=1e-9)
    assert float(ctf["tilty"][0]) == pytest.approx(expected[1], abs=1e-9)


def test_the_micrograph_is_named_from_its_motion_file(tmp_path) -> None:
    paths = np.array(["m/7.npy", "m/7.npy", "m/3.npy"])
    _, particles = _convert_and_read(tmp_path, **{"motion/path": paths})
    assert particles["rlnMicrographName"].tolist() == paths.tolist()


def test_a_converted_file_reads_as_the_csfile_does(tmp_path, monkeypatch) -> None:
    """Every term, the shift and the magnification: .cs, or .cs to .star."""
    import torch

    import specter.io._cryosparc as reader
    from specter.io import extract_parameters_from_starfile

    values = {
        "ctf/tilt_A": np.array([[900.0, -400.0]] * 3, dtype=np.float32),
        "ctf/trefoil_A": np.array([[300.0, -150.0]] * 3, dtype=np.float32),
        "ctf/tetra_A": np.array([[3e4, -2e4, 1e4, 1.5e4]] * 3, dtype=np.float32),
        "ctf/anisomag": np.array([[0.02, 0.01, -0.01, 0.03]] * 3, dtype=np.float32),
    }
    _convert_and_read(tmp_path, **values)
    star = extract_parameters_from_starfile(str(next(tmp_path.glob("*.star"))))
    monkeypatch.setattr(reader, "Dataset", fake_dataset(**values))
    direct = reader._load_csfile_parameters("fake.cs", "quaternion")
    assert set(star.ctf_params) == set(direct.ctf_params)
    for name, value in direct.ctf_params.items():
        torch.testing.assert_close(
            star.ctf_params[name].double(),
            torch.as_tensor(value).double(),
            rtol=1e-4,
            atol=1e-7,
            msg=name,
        )
    for got, want in (
        (star.translations_angstrom, direct.translations_angstrom),
        (star.anisomag, direct.anisomag),
    ):
        torch.testing.assert_close(got.double(), want.double(), rtol=1e-5, atol=1e-5)


def test_rotations_round_trip_through_the_star_reader(tmp_path) -> None:
    from specter.io import extract_parameters_from_starfile

    out = tmp_path / "out.star"
    convert_csfile_to_starfile("fake.cs", str(out))
    (_, _, _, rotations, translations, ctf_params, scale, _, _, split) = (
        extract_parameters_from_starfile(str(out), halfset="all")
    )

    expected_R = roma.rotvec_to_rotmat(torch.tensor([[0.1, 0.2, 0.3]] * 3))
    assert torch.allclose(roma.unitquat_to_rotmat(rotations), expected_R, atol=1e-4)
    assert torch.allclose(translations, torch.tensor([[3.0, -3.0]] * 3), atol=1e-3)
    assert torch.allclose(ctf_params["dfu"], torch.full((3,), 10000.0), atol=1e-2)
    assert torch.allclose(ctf_params["dfang"], torch.full((3,), 45.0), atol=1e-3)
    assert torch.allclose(
        ctf_params["phaseshift"], torch.full((3,), math.pi / 2), atol=1e-5
    )
    assert torch.allclose(scale, torch.full((3,), 0.75), atol=1e-5)
    assert torch.equal(split, torch.tensor([1, 2, 1]))


@pytest.mark.parametrize(
    ("extra_args", "image_name"),
    [([], "000001@J1/particles.mrcs"), (["--image-basename"], "000001@particles.mrcs")],
    ids=["default", "image_basename"],
)
def test_cli_converts_a_csfile(
    tmp_path, monkeypatch: pytest.MonkeyPatch, extra_args, image_name
) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", fake_dataset())
    out = tmp_path / "cli.star"
    src = tmp_path / "fake.cs"
    src.touch()

    result = CliRunner().invoke(
        cli, ["convert", "cs2star", str(src), str(out), *extra_args]
    )

    assert result.exit_code == 0, result.output
    data = starfile.read(str(out))
    assert set(data) == {"optics", "particles"}
    assert data["particles"]["rlnImageName"].iloc[0] == image_name


def test_cli_refuses_to_clobber_an_existing_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", fake_dataset())
    out = tmp_path / "cli.star"
    out.write_text("do not lose me")
    src = tmp_path / "fake.cs"
    src.touch()

    result = CliRunner().invoke(cli, ["convert", "cs2star", str(src), str(out)])

    assert result.exit_code != 0
    assert "--overwrite" in result.output
    assert out.read_text() == "do not lose me"


def test_cli_overwrite_flag_replaces_an_existing_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", fake_dataset())
    out = tmp_path / "cli.star"
    out.write_text("replace me")
    src = tmp_path / "fake.cs"
    src.touch()

    result = CliRunner().invoke(
        cli, ["convert", "cs2star", str(src), str(out), "--overwrite"]
    )

    assert result.exit_code == 0, result.output
    assert set(starfile.read(str(out))) == {"optics", "particles"}


def test_cli_rejects_a_missing_input_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", fake_dataset())

    result = CliRunner().invoke(
        cli,
        ["convert", "cs2star", str(tmp_path / "nope.cs"), str(tmp_path / "o.star")],
    )

    assert result.exit_code != 0
    assert not (tmp_path / "o.star").exists()


def _split_datasets(shuffle_passthrough: bool = False) -> type:
    """
    A restack job's pair of files: the particles .cs carries only the image
    address, the passthrough .cs carries pose and CTF. Keyed by path so one
    patched ``Dataset`` serves both loads.
    """
    full = fake_dataset()().load("x")
    blob_keys = {"uid", "blob/path", "blob/idx", "blob/shape"}
    main = {k: v for k, v in full.items() if k in blob_keys}
    passthrough = {k: v for k, v in full.items() if k not in blob_keys - {"uid"}}

    if shuffle_passthrough:
        order = np.array([2, 0, 1])
        passthrough = {k: np.asarray(v)[order] for k, v in passthrough.items()}
        # Make a per-particle value that distinguishes the rows, so a join
        # that silently fell back to row order would be caught.
        main["uid"] = np.array([0, 1, 2], dtype=np.uint64)

    class FakeDataset(dict):
        @classmethod
        def load(cls, csfile_path: str) -> "FakeDataset":
            # Matched on the basename: pytest's tmp_path is named after the
            # test, so "passthrough" appears in the directory of both files.
            return cls(
                passthrough if "passthrough" in os.path.basename(csfile_path) else main
            )

    return FakeDataset


def test_passthrough_file_supplies_pose_and_ctf(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    out = tmp_path / "out.star"

    convert_csfile_to_starfile(
        "restacked.cs", str(out), passthrough_path="J1_passthrough.cs"
    )

    data = starfile.read(str(out))
    assert len(data["particles"]) == 3
    assert data["particles"]["rlnDefocusU"].iloc[0] == pytest.approx(10000.0)
    assert data["particles"]["rlnImageName"].iloc[0] == "000001@J1/particles.mrcs"


def test_passthrough_is_joined_on_uid_not_row_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(_convert, "Dataset", _split_datasets(shuffle_passthrough=True))
    out = tmp_path / "out.star"

    convert_csfile_to_starfile(
        "restacked.cs", str(out), passthrough_path="J1_passthrough.cs"
    )

    # uid order in the passthrough is [2, 0, 1]; rlnRandomSubset must still
    # follow the particles file's uid order, i.e. split [0, 1, 0] -> [1, 2, 1].
    particles = starfile.read(str(out))["particles"]
    assert list(particles["rlnRandomSubset"]) == [1, 2, 1]


def test_passthrough_with_mismatched_uids_is_rejected(tmp_path, monkeypatch) -> None:
    cls = _split_datasets()

    class Mismatched(dict):
        @classmethod
        def load(cls_, csfile_path: str) -> "Mismatched":
            d = dict(cls.load(csfile_path))
            if "passthrough" in os.path.basename(csfile_path):
                d["uid"] = np.array([7, 8, 9], dtype=np.uint64)
            return cls_(d)

    monkeypatch.setattr(_convert, "Dataset", Mismatched)

    with pytest.raises(KeyError, match="uid"):
        convert_csfile_to_starfile(
            "restacked.cs",
            str(tmp_path / "o.star"),
            passthrough_path="p_passthrough.cs",
        )


def test_image_prefix_is_prepended_to_the_stack_path(tmp_path) -> None:
    out = tmp_path / "out.star"
    convert_csfile_to_starfile("fake.cs", str(out), image_prefix="/data/CS-tutorial")

    particles = starfile.read(str(out))["particles"]
    assert (
        particles["rlnImageName"].iloc[0]
        == "000001@/data/CS-tutorial/J1/particles.mrcs"
    )


def test_cli_accepts_passthrough_and_image_prefix(tmp_path, monkeypatch) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    src = tmp_path / "restacked.cs"
    src.touch()
    pt = tmp_path / "J1_passthrough.cs"
    pt.touch()
    out = tmp_path / "cli.star"

    result = CliRunner().invoke(
        cli,
        [
            "convert",
            "cs2star",
            str(src),
            str(out),
            "--passthrough",
            str(pt),
            "--image-prefix",
            "/data/CS-tutorial",
        ],
    )

    assert result.exit_code == 0, result.output
    particles = starfile.read(str(out))["particles"]
    assert (
        particles["rlnImageName"]
        .iloc[0]
        .endswith("/data/CS-tutorial/J1/particles.mrcs")
    )


def test_image_basename_strips_the_directory(tmp_path) -> None:
    out = tmp_path / "out.star"
    convert_csfile_to_starfile("fake.cs", str(out), image_basename=True)

    # CryoSPARC's particle importer resolves images by filename inside a
    # data directory given separately, so the stored directory is noise.
    particles = starfile.read(str(out))["particles"]
    assert particles["rlnImageName"].iloc[0] == "000001@particles.mrcs"


def test_image_basename_composes_with_image_prefix(tmp_path) -> None:
    out = tmp_path / "out.star"
    convert_csfile_to_starfile(
        "fake.cs", str(out), image_basename=True, image_prefix="/import/stacks"
    )

    # Stripping then prefixing relocates the stack wholesale, for a copy
    # that no longer sits where CryoSPARC left it.
    particles = starfile.read(str(out))["particles"]
    assert particles["rlnImageName"].iloc[0] == "000001@/import/stacks/particles.mrcs"


def test_passthrough_is_discovered_beside_the_particles_file(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    src = tmp_path / "restacked_particles.cs"
    src.touch()
    (tmp_path / "J423_passthrough_particles.cs").touch()
    out = tmp_path / "out.star"

    # No passthrough_path given: the sibling is found by name.
    convert_csfile_to_starfile(str(src), str(out))

    particles = starfile.read(str(out))["particles"]
    assert particles["rlnDefocusU"].iloc[0] == pytest.approx(10000.0)


def test_ambiguous_passthrough_candidates_are_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    src = tmp_path / "restacked_particles.cs"
    src.touch()
    (tmp_path / "J1_passthrough_particles.cs").touch()
    (tmp_path / "J2_passthrough_particles.cs").touch()

    with pytest.raises(KeyError, match="more than one"):
        convert_csfile_to_starfile(str(src), str(tmp_path / "o.star"))


def test_incomplete_csfile_with_no_candidate_names_the_missing_columns(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    src = tmp_path / "restacked_particles.cs"
    src.touch()

    with pytest.raises(KeyError, match="alignments3D/pose"):
        convert_csfile_to_starfile(str(src), str(tmp_path / "o.star"))


def test_cli_reports_a_missing_passthrough_without_a_traceback(
    tmp_path, monkeypatch
) -> None:
    from click.testing import CliRunner

    from specter.cli._cli import cli

    monkeypatch.setattr(_convert, "Dataset", _split_datasets())
    src = tmp_path / "restacked_particles.cs"
    src.touch()

    result = CliRunner().invoke(
        cli, ["convert", "cs2star", str(src), str(tmp_path / "o.star")]
    )

    assert result.exit_code != 0
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "alignments3D/pose" in result.output
