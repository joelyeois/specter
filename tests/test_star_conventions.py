"""
RELION ``.star`` files: the conventions of what is read, changed and written.

`_relion_model` is RELION 5's image model, transcribed from its source. On
2026-12-27 the reader and the writer were also compared with images made by
RELION itself (``ObservationModel::predictObservation``, commit 6331fe60): every
coefficient alone, all of them together with beam tilt, phase shift and
anisotropic magnification, and files specter wrote. All agreed to 0.6%, against
0.5% for a plain defocus, which is the two programs' interpolation of the map.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import starfile
import torch

from specter.aberrations import _functions as fn
from specter.io import (
    create_particle_starfile,
    extract_parameters_from_starfile,
    extract_particle_parameters,
    open_particle_file,
    particle_ctf_groups,
)

KV, CS, ALPHA, PIXEL, N = 100.0, 2.7, 0.1, 1.0, 6
WAVELENGTH = 12.2643247 / math.sqrt(KV * 1e3 * (1 + KV * 1e3 * 0.978466e-6))
FINEST = 2.5
#: Coefficients of about a radian each at FINEST, in RELION's orders.
_K = 1 / FINEST
EVEN = np.array([0.5, 1.2, -0.9, 1.1, 0.8, -1.0, 0.7, 1.3, -0.9]) / (
    np.array([1.0] + [_K**2] * 3 + [_K**4] * 5)
)
ODD = np.array([2.0, -1.5, 1.5, 1.0, -1.2, 1.8]) / np.array([_K] * 2 + [_K**3] * 4)
MAGNIFICATION = (1.012, 0.006, -0.004, 0.991)


def _text(values: np.ndarray) -> str:
    return "[" + ",".join(f"{v:.10g}" for v in values) + "]"


def _write(path: Path, groups: list[dict], **particle: object) -> str:
    """A two-block file; particles are dealt to the optics `groups` in turn."""
    g = np.random.default_rng(1)
    optics = pd.DataFrame(
        [
            {
                "rlnOpticsGroup": i + 1,
                "rlnOpticsGroupName": f"g{i + 1}",
                "rlnVoltage": KV,
                "rlnSphericalAberration": CS,
                "rlnAmplitudeContrast": ALPHA,
                "rlnImagePixelSize": PIXEL,
                "rlnImageSize": 64,
                "rlnImageDimensionality": 2,
                **group,
            }
            for i, group in enumerate(groups)
        ]
    )
    particles = {
        "rlnImageName": [f"{i + 1}@x.mrcs" for i in range(N)],
        "rlnOpticsGroup": np.arange(N) % len(groups) + 1,
        "rlnMicrographName": [f"m{i // 2}.mrc" for i in range(N)],
        "rlnRandomSubset": np.arange(N) % 2 + 1,
        "rlnAngleRot": g.uniform(-180, 180, N),
        "rlnAngleTilt": g.uniform(5, 175, N),
        "rlnAnglePsi": g.uniform(-180, 180, N),
        "rlnOriginXAngst": g.uniform(-4, 4, N),
        "rlnOriginYAngst": g.uniform(-4, 4, N),
        "rlnDefocusU": np.full(N, 9600.0),
        "rlnDefocusV": np.full(N, 9000.0),
        "rlnDefocusAngle": np.linspace(0, 150, N),
        "rlnPhaseShift": np.full(N, 20.0),
        **particle,
    }
    starfile.write({"optics": optics, "particles": pd.DataFrame(particles)}, path)
    return str(path)


def _grid() -> tuple[np.ndarray, np.ndarray]:
    f = np.fft.fftfreq(48, PIXEL)
    y, x = np.meshgrid(f, f, indexing="ij")
    inside = np.hypot(x, y) < _K
    return x[inside], y[inside]


def _relion_model(path: str, row: int) -> tuple[np.ndarray, np.ndarray]:
    """
    RELION's two phases for one particle, over `_grid`.

    The first is ``gamma`` of `CTF::getCTF`, whose negated sine it multiplies
    by; the second that of the complex factor from `getPhaseCorrection` and
    the origin. Both at frequencies corrected for magnification, but the origin.
    """
    blocks = starfile.read(path)
    p = blocks["particles"].iloc[row]
    o = blocks["optics"].set_index("rlnOpticsGroup").loc[p["rlnOpticsGroup"]]
    x0, y0 = _grid()
    m = [o.get(f"rlnMagMat{c}", d) for c, d in zip(("00", "01", "10", "11"), "1001")]
    m = [float(v) for v in m]
    x, y = m[0] * x0 + m[1] * y0, m[2] * x0 + m[3] * y0
    k, phi = np.hypot(x, y), np.arctan2(y, x)

    def radial(n: int, order: int) -> np.ndarray:
        total = np.zeros_like(k)
        for j in range((n - order) // 2 + 1):  # Zernike::prepCoeffs
            c = (1 - 2 * (j % 2)) * math.factorial(n - j)
            c /= math.factorial(j) * math.factorial((n + order) // 2 - j)
            c /= math.factorial((n - order) // 2 - j)
            total += c * k ** (n - 2 * j)
        return total

    def z(m: int, n: int) -> np.ndarray:  # Zernike::Z
        turn = np.cos(m * phi) if m >= 0 else np.sin(-m * phi)
        return radial(n, abs(m)) * turn

    def vector(name: str, size: int) -> np.ndarray:
        text = str(o.get(name, _text(np.zeros(size))))
        return np.array([float(v) for v in text.strip("[]").split(",")])

    even, odd = np.zeros_like(k), np.zeros_like(k)
    for i, c in enumerate(vector("rlnEvenZernike", 9)):
        j = int(math.sqrt(i))  # Zernike::evenIndexToMN
        even += c * z(2 * (i - j * j - j), 2 * j)
    coefficients = vector("rlnOddZernike", 6)
    scale = o["rlnSphericalAberration"] * 20000 * WAVELENGTH**2 * math.pi
    for axis, first, third in (("X", 1, 4), ("Y", 0, 3)):  # TiltHelper::insertTilt
        term = -scale * float(o.get(f"rlnBeamTilt{axis}", 0.0)) / 3
        coefficients[first] += 2 * term
        coefficients[third] += term
    for i, c in enumerate(coefficients):
        j = int((math.sqrt(1 + 4 * i) - 1) / 2)  # Zernike::oddIndexToMN
        n = 2 * j + 1
        odd += c * z(2 * (i - (j * j + j)) - n, n)

    along = phi - math.radians(p["rlnDefocusAngle"])
    defocus = p["rlnDefocusU"] * np.cos(along) ** 2
    defocus = defocus + p["rlnDefocusV"] * np.sin(along) ** 2
    gamma = -math.pi * WAVELENGTH * defocus * k**2
    gamma += math.pi / 2 * o["rlnSphericalAberration"] * 1e7 * WAVELENGTH**3 * k**4
    gamma += even - math.radians(p["rlnPhaseShift"])
    origin = p["rlnOriginXAngst"] * x0 + p["rlnOriginYAngst"] * y0
    return gamma, odd + 2 * math.pi * origin


def _specter_model(path: str, row: int) -> tuple[np.ndarray, np.ndarray]:
    """The same two phases from what specter reads of the file."""
    found = extract_particle_parameters(path)
    x0, y0 = _grid()
    fourier = np.eye(2)
    if found.anisomag is not None:
        fourier = torch.inverse(found.anisomag[row].double()).mT.numpy()
    x, y = fourier @ np.stack([x0, y0])
    kx, ky = torch.tensor(x), torch.tensor(y)
    k, angle = torch.hypot(kx, ky), torch.arctan2(kx, ky)
    c = {name: v[row].double() for name, v in found.ctf_params.items()}
    along = torch.arctan2(ky, kx) - torch.deg2rad(c["dfang"])
    defocus = c["dfu"] * torch.cos(along) ** 2 + c["dfv"] * torch.sin(along) ** 2
    gamma = -math.pi * WAVELENGTH * defocus * k**2
    gamma = gamma + math.pi / 2 * c["cs"] * WAVELENGTH**3 * k**4 - c["phaseshift"]
    gamma = gamma + fn.tetrafoil(k, angle, *(c[f"tetrafoil{i}"] for i in range(1, 5)))
    chi = fn.beamtilt(k**2, ky, kx, WAVELENGTH, c["cs"], c["tiltx"], c["tilty"])
    chi = chi + fn.trefoil(k, angle, c["trefoil1"], c["trefoil2"])
    shift = found.translations_angstrom[row].double()
    return (
        gamma.numpy(),
        (-chi + 2 * math.pi * (shift[0] * kx + shift[1] * ky)).numpy(),
    )


def _assert_same_image(path: str, tolerance: float = 2e-3) -> None:
    for row in range(N):
        for got, want in zip(
            _specter_model(path, row), _relion_model(path, row), strict=True
        ):
            np.testing.assert_allclose(got, want, atol=tolerance)


CASES = {
    "plain": {},
    "beam tilt": {"rlnBeamTiltX": 0.35, "rlnBeamTiltY": -0.6},
    "even": {"rlnEvenZernike": _text(EVEN)},
    "odd": {"rlnOddZernike": _text(ODD)},
    "magnification": dict(
        zip([f"rlnMagMat{c}" for c in ("00", "01", "10", "11")], MAGNIFICATION)
    ),
}
CASES["everything"] = {k: v for case in list(CASES.values()) for k, v in case.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_a_file_is_read_as_relion_reads_it(tmp_path: Path, case: str) -> None:
    path = _write(tmp_path / "p.star", [CASES[case]])
    _assert_same_image(path)
    if case != "plain":
        plain = _write(tmp_path / "plain.star", [{}])
        change = [
            np.abs(a - b).max()
            for a, b in zip(_relion_model(path, 1), _relion_model(plain, 1))
        ]
        assert max(change) > 0.3


@pytest.mark.parametrize("which", range(15))
def test_every_coefficient_is_read_alone(tmp_path: Path, which: int) -> None:
    vectors = [np.zeros(9), np.zeros(6)]
    source = np.concatenate([EVEN, ODD])
    vectors[which >= 9][which - 9 * (which >= 9)] = source[which]
    optics = {"rlnEvenZernike": _text(vectors[0]), "rlnOddZernike": _text(vectors[1])}
    _assert_same_image(_write(tmp_path / "p.star", [optics]))


def test_what_relion_ignores_is_ignored(tmp_path: Path) -> None:
    """RELION 3.1 and later read beam tilt from the optics block alone."""
    path = _write(tmp_path / "p.star", [{}], rlnBeamTiltX=np.full(N, 0.5))
    with pytest.warns(UserWarning, match="ignored, as RELION"):
        found = extract_parameters_from_starfile(path)
    assert not found.ctf_params["tiltx"].any()


def test_coefficients_beyond_the_fourth_order_are_refused(tmp_path: Path) -> None:
    text = _text(np.concatenate([EVEN, [0.0, 3.0]]))
    path = _write(tmp_path / "p.star", [{"rlnEvenZernike": text}])
    with pytest.raises(ValueError, match="fourth order"):
        extract_parameters_from_starfile(path)


def _terms(seed: int = 5) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    size = {
        **{"tiltx": 6e-4, "tilty": 6e-4, "trefoil1": 8.0, "trefoil2": 8.0},
        **{f"tetrafoil{i}": 25.0 for i in range(1, 5)},
    }
    return {k: v * torch.randn(N, generator=g) for k, v in size.items()}


def test_written_terms_reach_relion_and_come_back(tmp_path: Path) -> None:
    ctf = {
        "cs": torch.full((N,), CS * 1e7),
        "dfu": torch.full((N,), 9500.0),
        "dfv": torch.full((N,), 9000.0),
        "dfang": torch.linspace(0, 150, N),
        "phaseshift": torch.full((N,), 0.4),
        **_terms(),
    }
    matrix = torch.tensor(MAGNIFICATION).reshape(2, 2)
    anisomag = torch.inverse(matrix.mT).expand(N, 2, 2).clone()
    shifts = 4 * torch.randn(N, 2, generator=torch.Generator().manual_seed(1))
    create_particle_starfile(
        torch.zeros(N, 16, 16),
        rotations=torch.nn.functional.normalize(torch.ones(N, 4), dim=1),
        translations=shifts,
        alpha=ALPHA,
        voltage=KV,
        dx=PIXEL,
        filename="p",
        output_dir=str(tmp_path),
        ctf_params=ctf,
        anisomag=anisomag,
        micrographs=np.arange(N) // 2,
        halfset=np.arange(N) % 2 + 1,
    )
    path = str(tmp_path / "p.star")
    _assert_same_image(path)
    back = extract_parameters_from_starfile(path)
    for name, value in ctf.items():
        torch.testing.assert_close(back.ctf_params[name], value, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(back.translations_angstrom, shifts, rtol=0, atol=1e-4)
    assert back.halfset_labels.tolist() == [1, 2] * (N // 2)
    assert particle_ctf_groups(path, "micrograph").tolist() == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize("mixed", [False, True], ids=["plain", "all coefficients"])
def test_changing_one_term_leaves_the_rest(tmp_path: Path, mixed: bool) -> None:
    """RELION's coefficients share powers of the frequency; a change must not."""
    groups = [CASES["everything"], CASES["everything"]] if mixed else [{}, {}]
    path = _write(tmp_path / "p.star", groups)
    before = extract_parameters_from_starfile(path)
    source, rows, new = open_particle_file(path), np.array([1, 3, 5]), _terms()
    moved = np.tile([0.3, -0.2], (len(rows), 1))
    values = {k: v[rows].numpy() for k, v in new.items()}
    source.write_aberrations(rows, values, moved, ("beam_tilt", "tetrafoil"))
    source.save(tmp_path / "q.star")
    after = extract_parameters_from_starfile(str(tmp_path / "q.star"))
    changed = {"tiltx", "tilty", *(f"tetrafoil{i}" for i in range(1, 5))}
    for name, old in before.ctf_params.items():
        want = old.clone()
        if name in changed:
            want[rows] = new[name][rows]
        torch.testing.assert_close(
            after.ctf_params[name], want, rtol=2e-4, atol=1e-5, msg=name
        )
    shift = torch.tensor([0.3, -0.2])
    if before.anisomag is not None:
        shift = before.anisomag[0] @ shift
    want = before.translations_angstrom.clone()
    want[rows] -= shift
    torch.testing.assert_close(after.translations_angstrom, want, rtol=0, atol=2e-4)
    _assert_same_image(str(tmp_path / "q.star"))
    # Particles of one group now differ, and are still found as one group.
    blocks = starfile.read(tmp_path / "q.star")
    assert len(blocks["optics"]) > 2
    groups_found = particle_ctf_groups(tmp_path / "q.star", "exposure_group")
    assert groups_found.tolist() == [0, 1] * (N // 2)


def test_poses_and_defocus_are_written_back(tmp_path: Path) -> None:
    path = _write(tmp_path / "p.star", [CASES["everything"]])
    source, rows = open_particle_file(path), np.array([0, 4])
    g = torch.Generator().manual_seed(2)
    poses = torch.nn.functional.normalize(torch.randn(2, 4, generator=g), dim=1)
    shifts = torch.randn(2, 2, generator=g)
    source.write_poses(rows, poses, shifts)
    source.write_defocus(rows, np.full(2, 9100.0), np.full(2, 8800.0), np.full(2, 30.0))
    source.save(tmp_path / "q.star")
    before = extract_parameters_from_starfile(path)
    after = extract_parameters_from_starfile(str(tmp_path / "q.star"))
    same = (after.rotations[rows] * poses).sum(1).abs()
    torch.testing.assert_close(same, torch.ones(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        after.translations_angstrom[rows], shifts, atol=1e-4, rtol=0
    )
    assert after.ctf_params["dfu"][rows].tolist() == pytest.approx([9100.0] * 2)
    others = [1, 2, 3, 5]
    torch.testing.assert_close(
        after.translations_angstrom[others],
        before.translations_angstrom[others],
        atol=1e-4,
        rtol=0,
    )
    for name, value in before.ctf_params.items():
        torch.testing.assert_close(
            after.ctf_params[name][others], value[others], rtol=1e-4, atol=1e-5
        )
