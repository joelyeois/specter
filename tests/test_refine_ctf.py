"""
Per-group CTF refinement (`specter.refine`) against ground truth.

Particles are simulated from a small synthetic map in four groups
("micrographs"), each with its own mean defocus and astigmatism. The stored
CTF of every group is then put off by a known offset in mean defocus and in
both astigmatism components, and the fit against the true, fixed map must
recover each group's offset. With the stored CTF already right the fit must
find nothing to correct, and the held-out test must not accept a change.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from specter.ghostbuster import Reconstructor
from specter.imaging import CTF, Poses
from specter.refine import (
    Scorer,
    accept_test,
    astigmatism_components,
    components_for,
    design_points,
    estimate_noise,
    GroupFit,
    fit_groups,
    fit_groups_in_rounds,
    from_astigmatism_components,
    offset_ctf,
    quadratic_minimum,
    score_offsets,
    shrink_halves,
    write_ctf_csfile,
)
from specter.settings import Propagation

BOX, VOXEL, VOLTAGE, DOSE = 48, 1.5, 300.0, 50.0
GROUPS, PER_GROUP = 4, 40
# True (m, x, y) error of each group's stored CTF, Angstrom; no Cs error (c = 0).
ERRORS = np.array(
    [
        [60.0, 80.0, -40.0, 0.0],
        [-50.0, -30.0, 70.0, 0.0],
        [30.0, -60.0, -60.0, 0.0],
        [-70.0, 40.0, 30.0, 0.0],
    ]
)
STEP = 50.0


def _volume() -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    axis = torch.arange(BOX, dtype=torch.float32) - BOX / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    V = torch.zeros(BOX, BOX, BOX)
    for _ in range(24):
        c = (torch.rand(3, generator=g) - 0.5) * 24
        s = 0.8 + 0.8 * torch.rand(1, generator=g)
        V += (4 + 6 * torch.rand(1, generator=g)) * torch.exp(
            -((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s**2)
        )
    return V


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _model(
    V: torch.Tensor, poses: Poses, params: dict[str, torch.Tensor]
) -> Reconstructor:
    return (
        Reconstructor(
            V,
            VOXEL,
            poses.quaternions,
            poses.shifts,
            params,
            VOLTAGE,
            DOSE,
            propagation=Propagation(scattering_model="rytov"),
            micro_batchsize=None,
        )
        .to(_device())
        .eval()
    )


@pytest.fixture(scope="module")
def data() -> dict:
    """True CTF, groups and noisy images."""
    n = GROUPS * PER_GROUP
    V = _volume()
    poses = Poses.random(n, shift=2.0, seed=0)
    params = {
        k: v.clone()
        for k, v in CTF.sample(n, defocus=[12000.0, 12000.0], seed=0).params.items()
    }
    groups = np.repeat(np.arange(GROUPS), PER_GROUP)
    # Each group: its own mean defocus and astigmatism, shared by its particles.
    g = np.random.default_rng(3)
    mean = torch.as_tensor(
        np.repeat(g.uniform(9000, 15000, GROUPS), PER_GROUP), dtype=torch.float32
    )
    ax = torch.as_tensor(
        np.repeat(g.uniform(-300, 300, GROUPS), PER_GROUP), dtype=torch.float32
    )
    ay = torch.as_tensor(
        np.repeat(g.uniform(-300, 300, GROUPS), PER_GROUP), dtype=torch.float32
    )
    params["dfu"], params["dfv"], params["dfang"] = from_astigmatism_components(
        mean, ax, ay
    )
    truth = _model(V, poses, params)
    dev = _device()
    with torch.no_grad():
        clean = torch.cat(
            [
                truth(torch.arange(i, min(i + 16, n), device=dev)).cpu()
                for i in range(0, n, 16)
            ]
        )
    noise = torch.Generator().manual_seed(11)
    images = clean + 0.5 * clean.std() * torch.randn(clean.shape, generator=noise)
    return dict(V=V, poses=poses, params=params, groups=groups, images=images)


def _offset_params(params: dict, groups: np.ndarray, errors: np.ndarray) -> dict:
    """Stored CTF = truth minus each group's error (so the fit should find +error)."""
    off = torch.as_tensor(-errors[groups], dtype=torch.float32)
    return dict(offset_ctf(params, off).params)


def _fit(data: dict, stored: dict) -> tuple:
    model = _model(data["V"], data["poses"], stored)
    scorer = Scorer(BOX, VOXEL, (20.0, 3.2), _device())
    pos = np.arange(len(data["groups"]))
    estimate_noise(model, data["images"], pos, scorer)
    active = components_for(("defocus", "astig"))
    pts = design_points(active, STEP)
    L = score_offsets(model, data["images"], pos, pts, scorer)
    return (
        model,
        scorer,
        fit_groups(L, data["groups"], pts, active, STEP, min_particles=10),
    )


def test_components_round_trip():
    rng = np.random.default_rng(0)
    u = rng.uniform(5000, 20000, 50)
    v = u - rng.uniform(-400, 400, 50)
    a = rng.uniform(-180, 180, 50)
    m, x, y = astigmatism_components(u, v, a)
    u2, v2, a2 = from_astigmatism_components(m, x, y)
    m2, x2, y2 = astigmatism_components(u2, v2, a2)
    np.testing.assert_allclose([m2, x2, y2], [m, x, y], atol=1e-6)
    assert np.all(u2 >= v2)


def test_quadratic_minimum_recovers_a_known_bowl():
    pts = design_points(("m", "x", "y"), 10.0)[:, :3]
    c = np.array([3.0, -7.0, 5.0])
    H = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, -0.2], [0.0, -0.2, 1.0]])
    d = pts - c
    loss = np.einsum("pi,ij,pj->p", d, H, d) + 4.0
    v, ok = quadratic_minimum(pts, loss, bound=20.0)
    assert ok
    np.testing.assert_allclose(v, c, atol=1e-8)
    # A saddle has no minimum to report.
    v, ok = quadratic_minimum(pts, -loss, bound=20.0)
    assert not ok and np.all(v == 0)


def test_design_is_a_central_composite():
    assert design_points(("m", "x", "y"), 1.0).shape == (25, 4)
    p = design_points(("x", "y"), 1.0)
    assert p.shape == (13, 4) and np.all(p[:, 0] == 0)


def test_fit_recovers_each_groups_ctf_error(data):
    _, _, fit = _fit(data, _offset_params(data["params"], data["groups"], ERRORS))
    assert fit.rejected == 0 and list(fit.keys) == list(range(GROUPS))
    err = np.abs(fit.offsets - ERRORS)
    assert err.max() < 15.0, (fit.offsets, ERRORS)


def test_correct_ctf_needs_no_correction(data):
    model, scorer, fit = _fit(data, data["params"])
    assert np.abs(fit.offsets).max() < 15.0, fit.offsets
    # Held-out: a spurious change is not accepted.
    pos = np.arange(len(data["groups"]))
    wrong = np.repeat(np.array([[40.0, -40.0, 40.0, 0.0]]), len(pos), axis=0)[
        :, None, :
    ]
    base = score_offsets(model, data["images"], pos, np.zeros((1, 4)), scorer)[:, 0]
    moved = score_offsets(model, data["images"], pos, wrong, scorer)[:, 0]
    assert not accept_test(base, moved)["accepted"]
    assert accept_test(moved, base)["accepted"]


def test_written_csfile_changes_only_the_ctf_rows():
    dt = np.dtype(
        [
            ("uid", "<u8"),
            ("ctf/df1_A", "<f4"),
            ("ctf/df2_A", "<f4"),
            ("ctf/df_angle_rad", "<f4"),
            ("ctf/cs_mm", "<f4"),
            ("alignments3D/split", "<u4"),
        ]
    )
    cs = np.zeros(6, dtype=dt)
    cs["uid"] = np.arange(6)
    cs["ctf/df1_A"], cs["ctf/df2_A"] = 15000 + np.arange(6), 14800 + np.arange(6)
    cs["ctf/df_angle_rad"] = 0.3
    cs["ctf/cs_mm"] = 2.7
    rows = np.array([1, 4])
    out = write_ctf_csfile(
        cs, rows, np.array([[10.0, 0.0, 0.0, 0.0], [0.0, 25.0, -5.0, -0.02]])
    )
    untouched = np.setdiff1d(np.arange(6), rows)
    assert np.array_equal(out[untouched], cs[untouched])
    for f in ("uid", "alignments3D/split"):
        assert np.array_equal(out[f], cs[f])
    # Cs moves only where its offset is nonzero.
    assert out["ctf/cs_mm"][1] == cs["ctf/cs_mm"][1]
    assert abs(float(out["ctf/cs_mm"][4]) - (2.7 - 0.02)) < 1e-6
    m0, *_ = astigmatism_components(
        cs["ctf/df1_A"][1], cs["ctf/df2_A"][1], np.degrees(cs["ctf/df_angle_rad"][1])
    )
    m1, *_ = astigmatism_components(
        out["ctf/df1_A"][1], out["ctf/df2_A"][1], np.degrees(out["ctf/df_angle_rad"][1])
    )
    assert abs(float(m1 - m0) - 10.0) < 1e-2


def test_rounds_reach_an_error_beyond_the_design(data):
    """One group 3.5 design steps off: one round clips at two, a second finds the rest."""
    big = np.array([[0.0, 3.5 * STEP, 0.0, 0.0]] * GROUPS)
    model = _model(
        data["V"], data["poses"], _offset_params(data["params"], data["groups"], big)
    )
    scorer = Scorer(BOX, VOXEL, (20.0, 3.2), _device())
    pos = np.arange(len(data["groups"]))
    estimate_noise(model, data["images"], pos, scorer)
    active = components_for(("astig",))
    pts = design_points(active, STEP)
    one = fit_groups_in_rounds(
        model, data["images"], pos, data["groups"], pts, active, STEP, 10, 1, scorer
    )
    assert np.allclose(one.offsets[:, 1], 2 * STEP)
    two = fit_groups_in_rounds(
        model, data["images"], pos, data["groups"], pts, active, STEP, 10, 2, scorer
    )
    assert np.abs(two.offsets - big).max() < 15.0, two.offsets


def test_shrinkage_trusts_small_groups_less():
    """Same true spread, same per-particle noise: a 5-particle group is pulled further to the mean."""
    rng = np.random.default_rng(0)
    k = 400
    true = rng.normal(0, 10, k)
    n = np.where(np.arange(k) % 2 == 0, 100, 5)
    a = true + rng.normal(0, 30, k) / np.sqrt(n)
    b = true + rng.normal(0, 30, k) / np.sqrt(n)
    fa = GroupFit(np.arange(k), np.c_[np.zeros(k), a, np.zeros(k), np.zeros(k)], 0, n)
    fb = GroupFit(np.arange(k), np.c_[np.zeros(k), b, np.zeros(k), np.zeros(k)], 0, n)
    sa, _, report = shrink_halves(fa, fb)

    def gain(sel: np.ndarray) -> float:
        fitted = np.array([sa[i][1] for i in np.arange(k)[sel]])
        return float(np.polyfit(a[sel], fitted, 1)[0])

    assert gain(n == 100) > 0.85 and gain(n == 5) < 0.6
    assert 0.8 < report["x"]["tau"] / 10 < 1.2


def test_micrograph_groups_fall_back_to_the_motion_path():
    """A refinement export has no location/ fields; motion/path still names each micrograph."""
    from specter.pipelines._refine import group_keys

    dt = np.dtype([("uid", "<u8"), ("motion/path", "S16"), ("ctf/exp_group_id", "<u4")])
    cs = np.zeros(6, dtype=dt)
    cs["motion/path"] = [b"a.npy", b"b.npy", b"a.npy", b"c.npy", b"b.npy", b"a.npy"]
    cs["ctf/exp_group_id"] = [1, 1, 1, 2, 1, 1]
    keys, field = group_keys(cs, "micrograph")
    assert field == "motion/path"
    assert (
        keys[0] == keys[2] == keys[5]
        and keys[1] == keys[4]
        and len(set(keys.tolist())) == 3
    )
    keys, field = group_keys(cs, "exposure_group")
    assert field == "ctf/exp_group_id" and len(set(keys.tolist())) == 2
    keys, field = group_keys(cs, "global")
    assert field is None and not keys.any()
    with pytest.raises(ValueError):
        group_keys(cs[["uid"]], "micrograph")


def test_global_cs_and_defocus_are_recovered_jointly(data):
    """A global Cs error and a global defocus error, fitted together from every particle."""
    from specter.pipelines._refine import default_cs_step

    err = np.array([[40.0, 0.0, 0.0, 0.4]] * GROUPS)  # 40 A defocus, 0.4 mm Cs
    stored = _offset_params(data["params"], data["groups"], err)
    model = _model(data["V"], data["poses"], stored)
    scorer = Scorer(BOX, VOXEL, (20.0, 3.2), _device())
    pos = np.arange(len(data["groups"]))
    estimate_noise(model, data["images"], pos, scorer)
    steps = dict(m=STEP, x=STEP, y=STEP, c=default_cs_step(3.2, VOLTAGE))
    axes = ("m", "c")
    fit = fit_groups_in_rounds(
        model,
        data["images"],
        pos,
        np.zeros(len(pos), np.int64),
        design_points(axes, steps),
        axes,
        steps,
        10,
        3,
        scorer,
    )
    m, c = fit.offsets[0, 0], fit.offsets[0, 3]
    assert abs(m - 40.0) < 15.0 and abs(c - 0.4) < 0.08, (m, c)
    corr = fit.correlation[0]
    assert corr.shape == (2, 2) and abs(corr[0, 1]) < 1.0


def test_cs_offset_keeps_the_stored_beam_tilt():
    """Changing Cs rescales the tilt angle so Cs sin(tilt), the .cs tilt_A, is unchanged."""
    params = {
        k: v.clone()
        for k, v in CTF.sample(3, defocus=[12000.0, 12000.0], seed=0).params.items()
    }
    params["tiltx"] = torch.full((3,), 1e-3)
    params["tilty"] = torch.full((3,), -2e-3)
    new = offset_ctf(params, torch.tensor([0.0, 0.0, 0.0, 0.3])).params
    for t in ("tiltx", "tilty"):
        before = params["cs"] * torch.sin(params[t])
        after = new["cs"] * torch.sin(new[t])
        torch.testing.assert_close(after, before)
    torch.testing.assert_close(new["cs"], params["cs"] + 0.3e7)
