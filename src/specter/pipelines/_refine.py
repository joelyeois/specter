"""`specter refine ctf`: per-group CTF correction from a finished gold-standard reconstruction."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch

from ..progress import console, format_elapsed, section

Grouping = Literal["micrograph", "exposure_group", "global"]
# Fields that identify a group, in order of preference. A particle .cs often
# carries no location/ fields (e.g. an export from a refinement job), but its
# motion/path still names one motion-corrected movie per micrograph.
GROUP_FIELDS: dict[str, tuple[str, ...]] = {
    "micrograph": (
        "location/micrograph_uid",
        "location/micrograph_path",
        "motion/path",
    ),
    "exposure_group": ("ctf/exp_group_id",),
    "global": (),
}


def group_keys(
    cs: np.ndarray, per: str, field: str | None = None
) -> tuple[np.ndarray, str | None]:
    """
    Integer group key of every row of a particle table.

    Parameters
    ----------
    cs : np.ndarray
        The structured array of a CryoSPARC ``.cs`` file.
    per : {"micrograph", "exposure_group", "global"}
        Grouping.
    field : str, optional
        Field to group by, overriding ``per``'s candidates.

    Returns
    -------
    tuple
        ``(keys, field)``: one ``int64`` key per row (equal keys share a
        group; any field type, paths included) and the field used, None for
        ``"global"``.
    """
    candidates = (field,) if field else GROUP_FIELDS[per]
    if not candidates:
        return np.zeros(len(cs), np.int64), None
    names = cs.dtype.names or ()
    for f in candidates:
        if f in names:
            _, inv = np.unique(np.asarray(cs[f]), return_inverse=True)
            return inv.astype(np.int64).ravel(), f
    raise ValueError(f"the .cs file has none of {list(candidates)} to group by {per}")


def _load_job(job_dir: Path) -> dict[str, Any]:
    path = job_dir / "job.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: --job must be a reconstruction's run directory"
        )
    record = json.loads(path.read_text())
    if record.get("type") != "reconstructions":
        raise ValueError(
            f"{job_dir} is a {record.get('type')!r} job, not a reconstruction"
        )
    if record.get("params", {}).get("halfset") != "gold":
        raise ValueError(
            f"{job_dir} is not a gold-standard run; CTF refinement needs both half maps"
        )
    return record


def _config_from_job(params: dict[str, Any]) -> Any:
    from ..config import ReconstructionConfig

    names = {f.name for f in dataclasses.fields(ReconstructionConfig)}
    return ReconstructionConfig(**{k: v for k, v in params.items() if k in names})


def _recorded_resolution(params: dict[str, Any]) -> float | None:
    """The job's gold-standard resolution in Angstrom (recorded as e.g. ``"1.593 Å"``), or None."""
    import re

    for key in ("resolution_gold_standard_masked", "resolution_gold_standard"):
        m = re.match(r"\s*([0-9.]+)", str(params.get(key, "")))
        if m:
            return float(m.group(1))
    return None


def default_step(resolution: float, voltage: float) -> float:
    """
    Design step (Angstrom) that changes the CTF phase by 0.5 rad at ``resolution``.

    Parameters
    ----------
    resolution : float
        The map's resolution (Angstrom): the band's high-frequency end.
    voltage : float
        Accelerating voltage (kV).
    """
    from ..constants import energy_to_wavelength

    k2 = 1.0 / resolution**2
    return 0.5 / (math.pi * float(energy_to_wavelength(voltage)) * k2)


def default_cs_step(resolution: float, voltage: float) -> float:
    """
    Design step for Cs (mm) that changes the CTF phase by 0.5 rad at ``resolution``.

    The Cs term of the phase is ``(pi / 2) Cs lambda^3 k^4``.

    Parameters
    ----------
    resolution : float
        The band's high-frequency end (Angstrom).
    voltage : float
        Accelerating voltage (kV).
    """
    from ..constants import energy_to_wavelength

    lam = float(energy_to_wavelength(voltage))
    return 0.5 / (0.5 * math.pi * lam**3 / resolution**4) / 1e7


class _Half:
    """One half's particles and model, with the given map loaded."""

    def __init__(
        self, config: Any, half: str, volume: Path, device: torch.device
    ) -> None:
        from ..ghostbuster import Ghostbuster
        from ..io import extract_parameters_from_csfile
        from ._reconstruct import _ghostbuster_kwargs

        cfg = dataclasses.replace(
            config,
            halfset=half,
            init_volume=str(volume),
            init_lowpass=None,
            fsc_ref=None,
            fsc_mask=None,
            cryosparc_ref=None,
            lr_R=None,
            lr_T=None,
            lr_D=None,
        )
        gb = Ghostbuster(run_dir=None, **_ghostbuster_kwargs(cfg))
        self.images = gb._images
        model, _ = gb._build_reconstructor_and_loader(gb._images, gb._voxel_size, 1)
        self.model = model.to(device).eval()
        self.voxel_size = float(gb._voxel_size)
        self.voltage = float(gb._voltage)
        self.rows = (
            extract_parameters_from_csfile(
                str(cfg.cs_file),
                halfset=cast(Literal["A", "B"], half),
                n_particles=cfg.n_particles,
            )[8]
            .flatten()
            .cpu()
            .numpy()
            .astype(np.int64)
        )
        if len(self.rows) != len(self.images):
            raise RuntimeError(
                f"half {half}: {len(self.rows)} rows for {len(self.images)} images"
            )

    def load_map(self, volume: Path) -> None:
        from ..io import read_mrc

        V, _ = read_mrc(str(volume))
        self.model.V.data.copy_(
            torch.as_tensor(V, dtype=self.model.V.dtype).to(self.model.V.device)
        )


def run_ctf_refinement(
    job_dir: str | Path,
    *,
    components: tuple[str, ...] = ("defocus", "astig"),
    per: Grouping = "micrograph",
    group_field: str | None = None,
    step: float | None = None,
    low_resolution: float = 20.0,
    resolution: float | None = None,
    holdout: float = 0.1,
    max_particles: int | None = None,
    min_particles: int = 10,
    rounds: int = 2,
    batch: int = 16,
    device: str = "cuda:0",
    z: float = 3.0,
    force: bool = False,
    seed: int = 0,
) -> Path:
    """
    Refine the transfer function of a gold-standard reconstruction's particles.

    Each half's particles are fitted against that half's own filtered map,
    held fixed, so the halves stay independent: a full quadratic in the
    freed offsets per group, in tiers (global Cs and defocus, then per-group
    defocus and astigmatism), shrunk by how far the two halves' group
    estimates agree. A
    held-out fraction of each half is kept out of the fit and scored
    against the other half's map under the input and the refined CTF; the
    refined CTF is written only if those particles are predicted better by
    ``z`` standard errors (or ``force``).

    Parameters
    ----------
    job_dir : str or Path
        Run directory of a gold-standard reconstruction (``.../J00N``).
    components : tuple of str
        Freed components: ``"defocus"`` (mean defocus), ``"astig"`` (both
        astigmatism components) and/or ``"cs"`` (spherical aberration). Cs
        is fitted first, globally and jointly with a global defocus offset,
        since the two trade off; the other components are then fitted per
        group on top of it.
    per : {"micrograph", "exposure_group", "global"}
        Grouping: one correction per micrograph (``location/micrograph_uid``,
        else ``location/micrograph_path``, else ``motion/path``), per
        ``ctf/exp_group_id``, or for the whole set.
    group_field : str, optional
        A ``.cs`` field to group by instead, e.g. ``"motion/path"``.
    step : float, optional
        Design step for defocus and astigmatism (Angstrom). Default: a 0.5
        rad phase change at the band's high-resolution end (`default_step`);
        the Cs step is set the same way (`default_cs_step`).
    low_resolution : float
        Low-resolution end of the band (Angstrom).
    resolution : float, optional
        High-resolution end of the band (Angstrom). Default: the job's
        gold-standard resolution, else Nyquist.
    holdout : float
        Fraction of each half kept out of the fit for the accept test.
    max_particles : int, optional
        Most particles per half used in the fit (a random subset). Default:
        all but the held-out fraction.
    min_particles : int
        Smallest group fitted; smaller groups keep their input CTF. Small
        groups that are fitted are shrunk harder (`shrink_halves`).
    rounds : int
        Fitting rounds. Each round after the first is centred on the
        previous estimate, so corrections larger than the design (two
        steps) are reached.
    batch : int
        Particles per forward pass.
    device : str
        Torch device.
    z : float
        Held-out improvement required, in standard errors.
    force : bool
        Write the refined CTF even if the held-out test does not accept it.
    seed : int
        Seed of the holdout and subset draws.

    Returns
    -------
    Path
        The new job's run directory, holding ``particles_ctf.cs`` and
        ``ctf_refine.json``.
    """
    import specter.jobs as jobs

    from ..refine import (
        NAXES,
        Scorer,
        accept_test,
        components_for,
        design_points,
        estimate_noise,
        fit_groups_in_rounds,
        score_offsets,
        shrink_halves,
        write_ctf_csfile,
    )

    start = time.time()
    job_dir = Path(job_dir).resolve()
    record = _load_job(job_dir)
    config = _config_from_job(record["params"])
    dev = torch.device(device)
    active = components_for(components)
    cs = np.load(config.cs_file)
    all_keys, key_field = group_keys(cs, per, group_field)
    maps = {h: job_dir / f"volume_{h}_filtered.mrc" for h in "AB"}
    for p in maps.values():
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found; the job must have finished both halves"
            )
    params = record["params"]
    res = resolution or _recorded_resolution(params)

    section("CTF refinement")
    console.print(
        f"  {job_dir}  |  free: {', '.join(components)}  |  per {per}"
        + (f" ({key_field}, {len(np.unique(all_keys))} groups)" if key_field else "")
    )

    # Tiers: spherical aberration with a global defocus first (the two trade
    # off, so they are fitted together and from every particle), then the
    # per-group components on top of it.
    tiers: list[tuple[str, tuple[str, ...]]] = []
    if "c" in active:
        tiers.append(("global", ("m", "c")))
    rest = tuple(a for a in active if a != "c")
    if rest:
        tiers.append((per, rest))

    rng = np.random.default_rng(seed)
    splits: dict[str, dict[str, np.ndarray]] = {}
    cum: dict[str, np.ndarray] = {}
    steps: dict[str, float] = {}
    band: tuple[float, float] = (low_resolution, 0.0)
    tier_reports = []
    for tier, (grouping, axes) in enumerate(tiers):
        fits = {}
        for h in ("A", "B"):
            half = _Half(config, h, maps[h], dev)
            if h not in splits:
                order = rng.permutation(len(half.rows))
                n_hold = int(round(holdout * len(order)))
                splits[h] = dict(
                    rows=half.rows,
                    groups=all_keys[half.rows],
                    hold=np.sort(order[:n_hold]),
                    fit=np.sort(order[n_hold:][:max_particles]),
                )
                cum[h] = np.zeros((len(half.rows), NAXES))
            if not steps:
                band_hi = max(float(res) if res else 0.0, 2.05 * half.voxel_size)
                band = (low_resolution, band_hi)
                st = step or default_step(band_hi, half.voltage)
                steps = dict(m=st, x=st, y=st, c=default_cs_step(band_hi, half.voltage))
            sp = splits[h]
            fit_pos = sp["fit"]
            groups = (
                sp["groups"]
                if grouping != "global"
                else np.zeros(len(sp["rows"]), np.int64)
            )
            scorer = Scorer(half.images.shape[-1], half.voxel_size, band, dev)
            estimate_noise(half.model, half.images, fit_pos, scorer, batch=batch)
            console.print(
                f"  tier {tier + 1} ({', '.join(axes)} per {grouping}), half {h}: "
                f"{len(fit_pos)} fitted, {len(sp['hold'])} held out, "
                f"{len(np.unique(groups))} groups, band {band[0]:g}-{band[1]:.2f} Å"
            )
            fits[h] = fit_groups_in_rounds(
                half.model,
                half.images,
                fit_pos,
                groups[fit_pos],
                design_points(axes, steps),
                axes,
                steps,
                min_particles,
                rounds,
                scorer,
                batch,
                base=cum[h][fit_pos],
            )
            console.print(
                f"    {len(fits[h].keys)} groups fitted, {fits[h].rejected} kept their input CTF"
            )
            del half
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        offA, offB, shrink = shrink_halves(fits["A"], fits["B"])
        for h, off in (("A", offA), ("B", offB)):
            g = (
                splits[h]["groups"]
                if grouping != "global"
                else np.zeros(len(splits[h]["rows"]), np.int64)
            )
            cum[h] += np.array([off.get(int(k), np.zeros(NAXES)) for k in g]).reshape(
                -1, NAXES
            )
        rep: dict[str, Any] = dict(
            axes=list(axes),
            per=grouping,
            groups={
                h: dict(fitted=int(len(fits[h].keys)), rejected=int(fits[h].rejected))
                for h in fits
            },
            shrinkage=shrink,
        )
        if grouping == "global" and "c" in axes:
            rep["cs_offset_mm"] = {
                h: float(fits[h].offsets[0, 3]) if len(fits[h].keys) else 0.0
                for h in fits
            }
            rep["defocus_offset_A"] = {
                h: float(fits[h].offsets[0, 0]) if len(fits[h].keys) else 0.0
                for h in fits
            }
            corr = {h: fits[h].correlation.get(0) for h in fits}
            rep["cs_defocus_correlation"] = {
                h: float(c[0, 1]) if c is not None else None for h, c in corr.items()
            }
            worst = max(
                (
                    abs(v)
                    for v in rep["cs_defocus_correlation"].values()
                    if v is not None
                ),
                default=0.0,
            )
            if worst > 0.95:
                rep["note"] = (
                    "Cs and defocus are nearly degenerate in this band "
                    f"(|correlation| {worst:.3f}); prefer fixing Cs at its nominal value."
                )
                console.print(f"  [yellow]{rep['note']}[/yellow]")
        tier_reports.append(rep)

    # Held-out: each half's held-out particles against the other half's map.
    old_all, new_all = [], []
    for h, other in (("A", "B"), ("B", "A")):
        half = _Half(config, h, maps[other], dev)
        hold = splits[h]["hold"]
        off = cum[h][hold]
        scorer = Scorer(half.images.shape[-1], half.voxel_size, band, dev)
        estimate_noise(half.model, half.images, hold, scorer, batch=batch)
        old = score_offsets(
            half.model, half.images, hold, np.zeros((1, NAXES)), scorer, batch=batch
        )[:, 0]
        new = score_offsets(
            half.model, half.images, hold, off[:, None, :], scorer, batch=batch
        )[:, 0]
        old_all.append(old)
        new_all.append(new)
        del half
    test = accept_test(np.concatenate(old_all), np.concatenate(new_all), z=z)
    write = test["accepted"] or force

    rows = np.concatenate([splits[h]["rows"] for h in ("A", "B")])
    offsets = np.concatenate([cum[h] for h in ("A", "B")])
    out_cs = write_ctf_csfile(cs, rows, offsets) if write else cs.copy()
    report = dict(
        input_job=str(job_dir),
        cs_file=str(config.cs_file),
        components=list(components),
        per=per,
        group_field=key_field,
        scattering_model=config.scattering_model,
        steps=steps,
        band=[float(b) for b in band],
        tiers=tier_reports,
        rms_offset={
            ax: float(np.sqrt((offsets[:, i] ** 2).mean()))
            for i, ax in enumerate(("m", "x", "y", "c"))
        },
        heldout=test,
        written="refined"
        if test["accepted"]
        else ("refined (forced)" if force else "input unchanged"),
    )

    # Run directories are base/[project/]reconstructions/J00N; the refinement
    # goes beside it, in the same project's numbering.
    project = record.get("project")
    root = job_dir.parents[2] if project else job_dir.parents[1]
    with jobs.Job("refinements", project, base_dir=root) as job:
        with open(job.dir / "particles_ctf.cs", "wb") as f:
            np.save(f, out_cs)
        (job.dir / "ctf_refine.json").write_text(
            json.dumps(report, indent=1, default=float)
        )
        job.log(dict(ctf_refinement=report))
        out_dir = job.dir

    section("Done")
    verdict = (
        f"accepted: held-out {test['mean']:+.3f} ± {test['se']:.3f} per particle, {100 * test['frac_better']:.0f}% better"
        if test["accepted"]
        else f"not accepted (held-out {test['mean']:+.3f} ± {test['se']:.3f}); {'written anyway (--force)' if force else 'input CTF written unchanged'}"
    )
    console.print(f"  {verdict}")
    console.print(
        f"  {out_dir / 'particles_ctf.cs'}  |  {format_elapsed(time.time() - start)}"
    )
    return out_dir
