"""
Per-group CTF refinement against a fixed map.

Each particle is imaged through the map under a small set of candidate
transfer functions around its stored one: offsets in mean defocus and in the
two components of astigmatism. The data's fit under each candidate is the
noise-weighted residual after a per-particle scale, the score
`specter.ghostbuster`'s held-out evaluation uses. Summed over a group of
particles (a micrograph, an exposure group, or the whole set), the scores
are fitted by a quadratic in the active offsets, whose minimum is that
group's correction.

An offset is the vector ``(m, x, y, c)``: mean defocus, the two astigmatism
components (Angstrom) and spherical aberration (mm). Astigmatism is parameterised by its two components in the image frame,
``x = a cos 2θ`` and ``y = a sin 2θ`` with ``a = (dfu - dfv) / 2`` and ``θ``
the astigmatism angle. Unlike ``(a, θ)``, the components are well defined
at zero astigmatism and add linearly, so one correction applies to every
particle of a micrograph whatever angle each was given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from ..imaging import CTF

if TYPE_CHECKING:
    from ..ghostbuster import Reconstructor

Component = Literal["defocus", "astig"]
# Offset axes: mean defocus, astigmatism x, astigmatism y (Angstrom), and
# spherical aberration (mm).
_AXES = ("m", "x", "y", "c")
NAXES = len(_AXES)
_ACTIVE = {"defocus": ("m",), "astig": ("x", "y"), "cs": ("c",)}


def astigmatism_components(
    dfu: np.ndarray | torch.Tensor,
    dfv: np.ndarray | torch.Tensor,
    dfang_deg: np.ndarray | torch.Tensor,
) -> tuple:
    """
    Mean defocus and the two astigmatism components.

    Parameters
    ----------
    dfu, dfv : array or tensor
        Defocus along and across the astigmatism axis (Angstrom).
    dfang_deg : array or tensor
        Astigmatism angle (degrees).

    Returns
    -------
    tuple
        ``(mean, x, y)`` with ``mean = (dfu + dfv) / 2``,
        ``x = a cos 2θ`` and ``y = a sin 2θ``, ``a = (dfu - dfv) / 2``.
    """
    lib = torch if isinstance(dfu, torch.Tensor) else np
    theta = dfang_deg * (math.pi / 180.0)
    a = 0.5 * (dfu - dfv)
    return 0.5 * (dfu + dfv), a * lib.cos(2 * theta), a * lib.sin(2 * theta)


def from_astigmatism_components(
    mean: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
) -> tuple:
    """
    Inverse of `astigmatism_components`.

    Parameters
    ----------
    mean, x, y : array or tensor
        Mean defocus and astigmatism components (Angstrom).

    Returns
    -------
    tuple
        ``(dfu, dfv, dfang_deg)`` with ``dfu >= dfv``. A pair given with
        ``dfu < dfv`` comes back swapped and turned by 90 degrees, which is
        the same transfer function.
    """
    lib = torch if isinstance(mean, torch.Tensor) else np
    a = lib.sqrt(x**2 + y**2)
    theta = 0.5 * lib.arctan2(y, x)
    return mean + a, mean - a, theta * (180.0 / math.pi)


def offset_ctf(params: dict[str, torch.Tensor], offsets: torch.Tensor) -> CTF:
    """
    The transfer function with ``(m, x, y, c)`` offsets applied.

    Parameters
    ----------
    params : dict of str to torch.Tensor
        CTF parameters of a batch (``dfu``, ``dfv``, ``dfang`` in degrees,
        and the rest), one row per particle.
    offsets : torch.Tensor
        Shape (4,) for one offset for the batch, or (B, 4) for one per
        particle: mean defocus and the two astigmatism components (Angstrom)
        and spherical aberration (mm).

    Returns
    -------
    CTF
        The offset parameters. A Cs offset also rescales the beam-tilt
        angles so that the stored tilt (``tilt_A = Cs sin(tilt)``, the form a
        ``.cs`` file records) is unchanged; every other term is unchanged.
    """
    mean, x, y = astigmatism_components(params["dfu"], params["dfv"], params["dfang"])
    o = offsets.to(mean)
    dm, dx, dy, dc = (o[..., i] for i in range(NAXES))
    dfu, dfv, dfang = from_astigmatism_components(mean + dm, x + dx, y + dy)
    p = dict(params)
    p["dfu"], p["dfv"], p["dfang"] = dfu, dfv, dfang
    if bool(torch.any(dc != 0)):
        cs_new = params["cs"] + dc * 1e7
        for t in ("tiltx", "tilty"):
            if t in params:
                p[t] = torch.arcsin(params["cs"] * torch.sin(params[t]) / cs_new)
        p["cs"] = cs_new
    return CTF(p)


def axis_steps(active: tuple[str, ...], step: float | dict[str, float]) -> np.ndarray:
    """Per-axis steps, shape (4,): ``step`` for every active axis, or a dict by axis."""
    out = np.ones(NAXES)
    for a in active:
        out[_AXES.index(a)] = step[a] if isinstance(step, dict) else step
    return out


def design_points(
    active: tuple[str, ...], step: float | dict[str, float]
) -> np.ndarray:
    """
    Offsets at which every particle is scored.

    A central composite design in the active axes: the centre; one and two
    steps either way along each axis; and the four corners one step out in
    each pair of axes, which determine the cross terms of the quadratic.

    Parameters
    ----------
    active : tuple of str
        Active axes among ``"m"``, ``"x"``, ``"y"``, ``"c"``.
    step : float or dict
        Step: one value for every active axis, or one per axis (Angstrom
        for ``m``, ``x``, ``y``; mm for ``c``).

    Returns
    -------
    np.ndarray
        Shape (P, 4): ``(m, x, y, c)`` offsets, zero on inactive axes.
    """
    steps = axis_steps(active, step)
    idx = [_AXES.index(a) for a in active]
    pts = [np.zeros(NAXES)]
    for i in idx:
        for s in (-2, -1, 1, 2):
            p = np.zeros(NAXES)
            p[i] = s * steps[i]
            pts.append(p)
    for a, i in enumerate(idx):
        for j in idx[a + 1 :]:
            for si in (-1, 1):
                for sj in (-1, 1):
                    p = np.zeros(NAXES)
                    p[i], p[j] = si * steps[i], sj * steps[j]
                    pts.append(p)
    return np.array(pts)


def _quadratic_features(z: np.ndarray) -> np.ndarray:
    """Columns ``1, z_i, z_i z_j (i <= j)`` of a full quadratic in ``z`` (P, d)."""
    d = z.shape[1]
    cols = [np.ones(len(z))] + [z[:, i] for i in range(d)]
    cols += [z[:, i] * z[:, j] for i in range(d) for j in range(i, d)]
    return np.stack(cols, axis=1)


def quadratic_fit(z: np.ndarray, loss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Gradient and Hessian at the origin of a full quadratic fitted to ``loss``.

    Parameters
    ----------
    z : np.ndarray
        Shape (P, d): the design points.
    loss : np.ndarray
        Shape (P,): loss at each point.

    Returns
    -------
    tuple
        ``(g, H)`` with shapes (d,) and (d, d).
    """
    d = z.shape[1]
    coef, *_ = np.linalg.lstsq(_quadratic_features(z), loss, rcond=None)
    g = coef[1 : d + 1]
    H = np.zeros((d, d))
    k = d + 1
    for i in range(d):
        for j in range(i, d):
            if i == j:
                H[i, i] = 2 * coef[k]
            else:
                H[i, j] = H[j, i] = coef[k]
            k += 1
    return g, H


def quadratic_minimum(
    z: np.ndarray, loss: np.ndarray, bound: float | np.ndarray, clip: bool = False
) -> tuple[np.ndarray, bool]:
    """
    Minimum of a full quadratic fitted to ``loss`` at points ``z``.

    Parameters
    ----------
    z : np.ndarray
        Shape (P, d): the design points in the active axes.
    loss : np.ndarray
        Shape (P,): summed loss at each point.
    bound : float or np.ndarray
        Largest accepted offset along each axis: beyond the design the
        quadratic is an extrapolation.
    clip : bool
        Clip a minimum beyond ``bound`` to it rather than reject the fit. A
        further round centred on the clipped value then finds the rest.

    Returns
    -------
    tuple
        ``(offset, ok)``: the minimiser (shape (d,)) and whether the fit is
        usable, i.e. the Hessian is positive definite and the minimum lies
        within ``bound`` (or was clipped to it). When it is not usable,
        ``offset`` is zero.
    """
    d = z.shape[1]
    g, H = quadratic_fit(z, loss)
    if np.any(np.linalg.eigvalsh(H) <= 0):
        return np.zeros(d), False
    v = -np.linalg.solve(H, g)
    if np.any(np.abs(v) > bound):
        if not clip:
            return np.zeros(d), False
        v = np.clip(v, -bound, bound)
    return v, True


@dataclass
class Scorer:
    """
    Noise-weighted residual of images against a model's predictions.

    The images and predictions are windowed, mean-subtracted and Fourier
    transformed; the residual after the best per-particle scale is weighted
    by ``1 / sigma^2`` per Fourier shell over the band, ``sigma^2`` being the
    residual power measured once, under the stored transfer function.

    Parameters
    ----------
    box : int
        Image size (pixels).
    pixel_size : float
        Pixel size (Angstrom).
    band : tuple of float
        Resolution band in Angstrom, ``(low, high)``, e.g. ``(20.0, 3.0)``.
    device : torch.device
        Where the arrays live.
    """

    box: int
    pixel_size: float
    band: tuple[float, float]
    device: torch.device
    weight: torch.Tensor | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        n, dev = self.box, self.device
        r = torch.arange(n, device=dev, dtype=torch.float32) - (n - 1) / 2
        rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2) / (n / 2)
        self.window = 0.5 - 0.5 * torch.cos(
            math.pi * torch.clamp((0.99 - rr) / (0.99 - 0.85), 0, 1)
        )
        fy = torch.fft.fftfreq(n, device=dev)
        fx = torch.fft.rfftfreq(n, device=dev)
        kpx = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) * n
        self.shell = torch.round(kpx).long()
        k = kpx / (n * self.pixel_size)
        lo, hi = self.band
        self.mask = ((k >= 1 / lo) & (k <= 1 / hi)).float()
        self.n_shell = int(self.shell.max()) + 1

    def spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """Windowed, mean-subtracted 2D real FFT of a batch of images."""
        x = x - x.mean(dim=(-2, -1), keepdim=True)
        return torch.fft.rfft2(x * self.window)

    def set_noise(self, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """
        Measure the residual power per shell from (data, prediction) spectra.

        Parameters
        ----------
        pairs : list of tuple
            ``(Y, P)`` spectra of a few batches under the stored CTF.
        """
        acc = torch.zeros(self.n_shell, device=self.device, dtype=torch.float64)
        cnt = torch.zeros_like(acc)
        for Y, P in pairs:
            m = self.mask
            s = (m * (Y * P.conj()).real).sum((-2, -1)) / (m * P.abs() ** 2).sum(
                (-2, -1)
            )
            R2 = ((Y - s[:, None, None] * P).abs() ** 2).double()
            acc.index_add_(0, self.shell.flatten(), R2.sum(0).flatten())
            cnt.index_add_(
                0, self.shell.flatten(), torch.full_like(R2[0], len(Y)).flatten()
            )
        sigma2 = (acc / cnt.clamp(min=1)).float()
        self.weight = self.mask / sigma2[self.shell].clamp(min=1e-30)

    def loss(self, Y: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """
        Per-particle weighted residual after the best scale, shape (B,).

        Parameters
        ----------
        Y, P : torch.Tensor
            Data and prediction spectra, shape (B, H, W // 2 + 1).
        """
        if self.weight is None:
            raise RuntimeError("Scorer.set_noise must be called before loss")
        w = self.weight
        a = (w * Y.abs() ** 2).sum((-2, -1)).double()
        c = (w * (Y * P.conj()).real).sum((-2, -1)).double()
        p = (w * P.abs() ** 2).sum((-2, -1)).double().clamp(min=1e-30)
        return a - c**2 / p


def score_offsets(
    model: Reconstructor,
    images: torch.Tensor,
    positions: np.ndarray,
    offsets: np.ndarray,
    scorer: Scorer,
    batch: int = 16,
) -> np.ndarray:
    """
    Loss of each particle under each candidate offset.

    Parameters
    ----------
    model : Reconstructor
        Holds the map, poses and stored CTF; its parameters are not changed.
    images : torch.Tensor
        The model's particle images (N, H, W), indexed like its poses.
    positions : np.ndarray
        Particle indices to score.
    offsets : np.ndarray
        Shape (P, 4): ``(m, x, y, c)`` offsets common to all particles, or
        shape (len(positions), P, 4) for per-particle offsets.
    scorer : Scorer
        With its noise spectrum set.
    batch : int
        Particles per forward pass.

    Returns
    -------
    np.ndarray
        Shape (len(positions), P).
    """
    dev = scorer.device
    per_particle = offsets.ndim == 3
    P = offsets.shape[-2]
    out = np.zeros((len(positions), P))
    o_all = torch.as_tensor(offsets, dtype=torch.float32, device=dev)
    with torch.no_grad():
        for start in range(0, len(positions), batch):
            pos = positions[start : start + batch]
            idx = torch.as_tensor(pos, device=dev)
            Y = scorer.spectrum(images[idx.cpu()].to(dev, torch.float32))
            waves = model.exit_waves(idx)
            params = dict(model._ctf(idx).params)
            for j in range(P):
                o = o_all[start : start + len(pos), j] if per_particle else o_all[j]
                img = model.images_from_waves(waves, idx, offset_ctf(params, o))
                out[start : start + len(pos), j] = (
                    scorer.loss(Y, scorer.spectrum(img)).cpu().numpy()
                )
    return out


def estimate_noise(
    model: Reconstructor,
    images: torch.Tensor,
    positions: np.ndarray,
    scorer: Scorer,
    batch: int = 16,
    limit: int = 1024,
) -> None:
    """Set ``scorer``'s noise spectrum from up to ``limit`` particles under the stored CTF."""
    dev = scorer.device
    pairs = []
    with torch.no_grad():
        for start in range(0, min(len(positions), limit), batch):
            idx = torch.as_tensor(positions[start : start + batch], device=dev)
            Y = scorer.spectrum(images[idx.cpu()].to(dev, torch.float32))
            pairs.append((Y, scorer.spectrum(model(idx))))
    scorer.set_noise(pairs)


@dataclass
class GroupFit:
    """
    Per-group offsets from one half.

    Attributes
    ----------
    keys : np.ndarray
        Group keys with a usable fit.
    offsets : np.ndarray
        Shape (len(keys), 4): ``(m, x, y, c)`` offsets, zero on inactive
        axes.
    rejected : int
        Groups too small, or whose quadratic had no minimum.
    counts : np.ndarray
        Particles fitted in each group of ``keys``.
    correlation : dict
        For each group of the last fit, the correlation matrix of its
        active axes implied by the fitted curvature (inverse Hessian).
        Near +-1 between ``c`` and ``m`` means the data cannot tell a Cs
        change from a defocus change.
    """

    keys: np.ndarray
    offsets: np.ndarray
    rejected: int
    counts: np.ndarray
    correlation: dict = field(default_factory=dict)


def fit_groups(
    losses: np.ndarray,
    groups: np.ndarray,
    points: np.ndarray,
    active: tuple[str, ...],
    step: float | dict[str, float],
    min_particles: int,
    clip: bool = False,
) -> GroupFit:
    """
    Fit each group's offset from its particles' losses.

    Parameters
    ----------
    losses : np.ndarray
        Shape (n, P): `score_offsets` output for the group members.
    groups : np.ndarray
        Shape (n,): each particle's group key.
    points : np.ndarray
        Shape (P, 4): the design.
    active : tuple of str
        Active axes.
    step : float or dict
        Design step(s); minima beyond two steps are rejected. The quadratic
        is fitted in step units, so axes in different units (Angstrom, mm)
        are equally well conditioned.
    min_particles : int
        Smallest group fitted.
    clip : bool
        Clip minima beyond two steps instead of rejecting them
        (`quadratic_minimum`).

    Returns
    -------
    GroupFit
    """
    cols = [_AXES.index(a) for a in active]
    scale = axis_steps(active, step)[cols]
    z = points[:, cols] / scale
    keys, offsets, counts, rejected = [], [], [], 0
    correlation: dict = {}
    for k in np.unique(groups):
        sel = groups == k
        if sel.sum() < min_particles:
            rejected += 1
            continue
        loss = losses[sel].sum(0)
        v, ok = quadratic_minimum(z, loss, bound=2.0, clip=clip)
        if not ok:
            rejected += 1
            continue
        o = np.zeros(NAXES)
        o[cols] = v * scale
        keys.append(k)
        offsets.append(o)
        counts.append(int(sel.sum()))
        if len(cols) > 1:
            cov = np.linalg.inv(quadratic_fit(z, loss)[1])
            sd = np.sqrt(np.diag(cov))
            correlation[int(k)] = cov / np.outer(sd, sd)
    return GroupFit(
        np.array(keys),
        np.array(offsets).reshape(-1, NAXES),
        rejected,
        np.array(counts, dtype=np.int64),
        correlation,
    )


def fit_groups_in_rounds(
    model: Reconstructor,
    images: torch.Tensor,
    positions: np.ndarray,
    groups: np.ndarray,
    points: np.ndarray,
    active: tuple[str, ...],
    step: float | dict[str, float],
    min_particles: int,
    rounds: int,
    scorer: Scorer,
    batch: int = 16,
    base: np.ndarray | None = None,
) -> GroupFit:
    """
    Fit group offsets in several rounds, each centred on the last.

    A round scores every particle at the design points shifted by its
    group's current offset, fits each group's quadratic, and clips a
    minimum beyond two steps to the edge of the design. The next round
    starts from there, so offsets larger than the design are reached in a
    few rounds rather than rejected.

    Parameters
    ----------
    model : Reconstructor
        Holds the fixed map, poses and stored CTF.
    images : torch.Tensor
        The model's particle images.
    positions : np.ndarray
        Particle indices fitted.
    groups : np.ndarray
        Group key of each fitted particle (``len(positions)``).
    points : np.ndarray
        Shape (P, 4): the design, relative to the current offset.
    active : tuple of str
        Active axes.
    step : float or dict
        Design step(s).
    min_particles : int
        Smallest group fitted.
    rounds : int
        Number of rounds.
    scorer : Scorer
        With its noise spectrum set.
    batch : int
        Particles per forward pass.
    base : np.ndarray, optional
        Shape (len(positions), 4): offsets already applied to each particle
        by an earlier tier (e.g. a global Cs), added to every candidate.

    Returns
    -------
    GroupFit
        Each group's summed offset over the rounds, excluding ``base``; ``counts`` are its
        fitted particles and ``rejected`` the groups never fitted.
    """
    total: dict[int, np.ndarray] = {}
    fit = None
    for _ in range(rounds):
        centre = np.array([total.get(int(k), np.zeros(NAXES)) for k in groups]).reshape(
            -1, NAXES
        )
        if base is not None:
            centre = centre + base
        losses = score_offsets(
            model,
            images,
            positions,
            centre[:, None, :] + points[None],
            scorer,
            batch=batch,
        )
        fit = fit_groups(losses, groups, points, active, step, min_particles, clip=True)
        for k, o in zip(fit.keys, fit.offsets):
            total[int(k)] = total.get(int(k), np.zeros(NAXES)) + o
    sizes = {int(k): int(n) for k, n in zip(*np.unique(groups, return_counts=True))}
    keys = np.array(sorted(total), dtype=np.int64)
    return GroupFit(
        keys,
        np.array([total[int(k)] for k in keys]).reshape(-1, NAXES),
        int(len(sizes) - len(keys)),
        np.array([sizes[int(k)] for k in keys], dtype=np.int64),
        fit.correlation if fit is not None else {},
    )


def shrink_halves(a: GroupFit, b: GroupFit) -> tuple[dict, dict, dict]:
    """
    Shrink each half's group offsets by how much of their spread is real.

    Per axis, the variance of the true offsets between groups, ``tau^2``, is
    the covariance of the two halves' estimates over the groups both
    fitted. A group's estimate from ``n`` particles has noise variance
    ``c / n``; ``c`` is fitted from the halves' differences,
    ``E[(a - b)^2] = c (1/n_a + 1/n_b)``. Each estimate is pulled towards
    the halves' common mean by ``tau^2 / (tau^2 + c / n)``, so a small
    micrograph's correction is trusted less than a large one's. With one
    group (a global fit), the offset is kept only if the halves agree to
    within half its size.

    Parameters
    ----------
    a, b : GroupFit
        The two halves' fits.

    Returns
    -------
    tuple
        ``(offsets_A, offsets_B, report)``: dicts from group key to the
        shrunk ``(m, x, y, c)`` offset for each half, and per-axis statistics.
    """
    common = np.intersect1d(a.keys, b.keys)
    ia = {k: i for i, k in enumerate(a.keys)}
    ib = {k: i for i, k in enumerate(b.keys)}
    A = np.array([a.offsets[ia[k]] for k in common]).reshape(-1, NAXES)
    B = np.array([b.offsets[ib[k]] for k in common]).reshape(-1, NAXES)
    na = np.array([a.counts[ia[k]] for k in common], dtype=np.float64)
    nb = np.array([b.counts[ib[k]] for k in common], dtype=np.float64)
    outA, outB = np.zeros_like(A), np.zeros_like(B)
    report: dict = {"groups_in_both": int(len(common))}
    for i, ax in enumerate(_AXES):
        x, y = A[:, i], B[:, i]
        if not np.any(x) and not np.any(y):
            continue
        if len(common) == 1:
            mean = 0.5 * (x[0] + y[0])
            keep = abs(x[0] - y[0]) < 0.5 * abs(mean)
            outA[0, i] = outB[0, i] = mean if keep else 0.0
            report[ax] = dict(A=float(x[0]), B=float(y[0]), applied=bool(keep))
            continue
        if len(common) < 2:
            continue
        tau2 = max(float(np.cov(x, y)[0, 1]), 0.0)
        c = float(np.mean((x - y) ** 2 / (1 / na + 1 / nb)))
        gm = 0.5 * (x.mean() + y.mean())
        sa = tau2 / (tau2 + c / na) if tau2 > 0 else np.zeros_like(na)
        sb = tau2 / (tau2 + c / nb) if tau2 > 0 else np.zeros_like(nb)
        outA[:, i] = gm + (x - gm) * sa
        outB[:, i] = gm + (y - gm) * sb
        r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
        n_med = float(np.median(np.r_[na, nb]))
        report[ax] = dict(
            r=r,
            tau=tau2**0.5,
            noise_at_median_n=(c / n_med) ** 0.5,
            shrink_at_median_n=tau2 / (tau2 + c / n_med) if tau2 > 0 else 0.0,
            mean=float(gm),
        )
    return (
        {k: outA[n] for n, k in enumerate(common)},
        {k: outB[n] for n, k in enumerate(common)},
        report,
    )


def accept_test(old: np.ndarray, new: np.ndarray, z: float = 3.0) -> dict:
    """
    Whether held-out particles are predicted better under the new CTF.

    Parameters
    ----------
    old, new : np.ndarray
        Per-particle losses of the held-out particles under the input and
        the refined CTF, each scored against the other half's map.
    z : float
        Required improvement in standard errors.

    Returns
    -------
    dict
        ``mean`` (new - old per particle, negative is better), ``se``,
        ``frac_better``, ``n`` and ``accepted``.
    """
    d = new - old
    n = len(d)
    se = float(d.std() / math.sqrt(n)) if n > 1 else float("inf")
    mean = float(d.mean()) if n else 0.0
    return dict(
        mean=mean,
        se=se,
        frac_better=float((d < 0).mean()) if n else 0.0,
        n=int(n),
        accepted=bool(n > 1 and mean < -z * se),
    )


def write_ctf_csfile(
    cs_in: np.ndarray, rows: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """
    A copy of a CryoSPARC particle table with per-row CTF offsets applied.

    Parameters
    ----------
    cs_in : np.ndarray
        The structured array of the input ``.cs`` file.
    rows : np.ndarray
        Row indices to change.
    offsets : np.ndarray
        Shape (len(rows), 4): ``(m, x, y, c)`` offsets (Angstrom, and mm for
        ``c``).

    Returns
    -------
    np.ndarray
        The table with ``ctf/df1_A``, ``ctf/df2_A``, ``ctf/df_angle_rad``
        and (for a nonzero ``c``) ``ctf/cs_mm`` replaced on ``rows``; every
        other field and row is untouched. ``ctf/tilt_A`` is kept: it is the
        Cs-independent form of the beam tilt.
    """
    out = cs_in.copy()
    df1 = cs_in["ctf/df1_A"][rows].astype(np.float64)
    df2 = cs_in["ctf/df2_A"][rows].astype(np.float64)
    ang = np.degrees(cs_in["ctf/df_angle_rad"][rows].astype(np.float64))
    mean, x, y = astigmatism_components(df1, df2, ang)
    u, v, a = from_astigmatism_components(
        mean + offsets[:, 0], x + offsets[:, 1], y + offsets[:, 2]
    )
    out["ctf/df1_A"][rows] = u.astype(out.dtype["ctf/df1_A"])
    out["ctf/df2_A"][rows] = v.astype(out.dtype["ctf/df2_A"])
    out["ctf/df_angle_rad"][rows] = np.radians(a).astype(out.dtype["ctf/df_angle_rad"])
    if offsets.shape[1] > 3 and np.any(offsets[:, 3] != 0):
        cs = cs_in["ctf/cs_mm"][rows].astype(np.float64) + offsets[:, 3]
        out["ctf/cs_mm"][rows] = cs.astype(out.dtype["ctf/cs_mm"])
    return out


def components_for(params: tuple[str, ...]) -> tuple[str, ...]:
    """The offset axes the requested components free."""
    axes: list[str] = []
    for p in params:
        if p not in _ACTIVE:
            raise ValueError(
                f"unknown CTF component {p!r}; choose from {sorted(_ACTIVE)}"
            )
        axes += [a for a in _ACTIVE[p] if a not in axes]
    return tuple(a for a in _AXES if a in axes)


__all__ = [
    "GroupFit",
    "Scorer",
    "NAXES",
    "accept_test",
    "astigmatism_components",
    "axis_steps",
    "components_for",
    "design_points",
    "estimate_noise",
    "fit_groups",
    "fit_groups_in_rounds",
    "from_astigmatism_components",
    "offset_ctf",
    "quadratic_fit",
    "quadratic_minimum",
    "score_offsets",
    "shrink_halves",
    "write_ctf_csfile",
]
