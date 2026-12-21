"""
`Reconstructor`: reconstructs a 3-D volume from single-particle images with
the same forward model as `imaging.Specimen`, optionally refining poses,
shifts and defocus.
"""

from __future__ import annotations

from specter import logger

import os
import warnings
from pathlib import Path
from dataclasses import asdict, replace
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler

from .._defaults import LR_DECAY, SCHEDULER
from ..io import read_mrc
from .. import nufft
from ..imaging import CTF, Exposure, ExitWave, Poses, Specimen
from ..fsc import MAP_TO_MODEL_FSC_THRESHOLD, FSCCurve, fsc_curve
from ..symmetries import apply_symmetry, get_rotation_matrices
from ._base_reconstructor import _BaseReconstructor
from ._converge import ADJOINT_TOLERANCE, out_of_memory
from ._resolution import EXACT_SUPPORT_INNER, exact_rotation_support
from ._memory import BatchPrediction, predict_batchsize
from ._io import (
    save_fsc_figure,
    save_halfmap_fsc_figure,
    save_plot3d_preview,
)
from ._losses import mse_loss
from ..settings import Optics, Propagation
from specter.options import Scheduler, SymmetryMode

#: Share of the FSC mask's weight beyond the exact-rotation window's flat
#: region above which `Reconstructor` warns.
_SUPPORT_WARNING_FRACTION = 0.01


class Reconstructor(_BaseReconstructor):
    """
    Differentiable 3D reconstruction module for cryo-EM/cryo-ET.

    Reconstructs a 3D electrostatic potential volume from 2D experimental images
    by minimising the discrepancy between simulated and observed images. Supports
    joint refinement of the volume, rotations, translations, and defocus.

    Typically constructed and driven by :class:`Ghostbuster`, but can be used
    directly when particle tensors are already available in memory.

    Parameters
    ----------
    V : torch.Tensor
        Initial volume estimate, shape (Z, Y, X).
    voxel_size : float
        Voxel size in Å.
    quaternions : torch.Tensor
        Per-particle rotation quaternions, shape (N, 4), in xyzw convention.
    translations : torch.Tensor
        Per-particle translations in Å, shape (N, 2).
    ctf_params : dict[str, torch.Tensor]
        Per-particle CTF parameters; each value has leading dimension N.
    scale : torch.Tensor, optional
        Per-particle scale, shape (N,) (e.g. cryoSPARC
        ``alignments3D/alpha``): the factor by which a particle's contrast is
        attenuated, as CryoSPARC fits it. It multiplies the predicted signal,
        ``N0 + scale * (prediction - N0)`` with ``N0`` the no-specimen count
        per pixel, over noise that does not change with it; a particle's
        gradient is therefore proportional to its scale and vanishes at zero.
        ``None`` (default) is 1 for every particle.
    voltage : float
        Electron beam accelerating voltage in kV.
    dose : float
        Total electron dose (fluence) per image in e⁻/Å².
    defocus_offset : torch.Tensor, optional
        Offset added to the per-particle defocus, in Å. None creates a fresh
        zero tensor for this reconstruction.
    lr : float, optional
        Learning rate for volume V. None disables V optimisation.
    lr_R : float, optional
        Learning rate for rotations. None disables rotation refinement.
    lr_T : float, optional
        Learning rate for translations. None disables translation refinement.
    lr_D : float, optional
        Learning rate for defocus offset. None disables defocus refinement.
    ctf_groups : torch.Tensor, optional
        Integer group of each particle, shape (N,), values ``0 .. G-1``: the
        unit (a micrograph, or an exposure group) that shares one refined
        astigmatism and mean-defocus correction. Required by `lr_A` and
        `lr_M` and by a starting `astigmatism_offset` or
        `group_defocus_offset`.
    astigmatism_offset : torch.Tensor, optional
        Per-group astigmatism correction in Å, shape (G, 2), applied in each
        particle's own astigmatism frame: component 0 lengthens the
        half-astigmatism ``(dfu - dfv) / 2`` along the particle's axis, and
        component 1 adds astigmatism at 45 degrees to it. As a vector,
        ``(h cos 2t, h sin 2t)`` with ``h`` the half-astigmatism and ``t`` the
        angle becomes ``(h + x) e + y e_perp``. Two components rather than a
        magnitude and an angle, whose angle wraps and is undefined at zero
        astigmatism. Default zeros when `lr_A` is set, else none.
    group_defocus_offset : torch.Tensor, optional
        Per-group mean-defocus correction in Å, shape (G,), added to dfu and
        dfv. Default zeros when `lr_M` is set, else none.
    cs_offset : torch.Tensor, optional
        Spherical-aberration offset in mm every particle shares, added to
        each particle's ``cs``. Default zero.
    lr_A : float, optional
        Learning rate for `astigmatism_offset`, in Å. None disables it.
    lr_M : float, optional
        Learning rate for `group_defocus_offset`, in Å. None disables it.
    lr_Cs : float, optional
        Learning rate for `cs_offset`, in mm. None disables it.
    prior_astigmatism : float or tuple of float, optional
        Standard deviation in Å of a zero-mean Gaussian prior on each group's
        astigmatism correction, one value for both components or one each.
        With it the refined value is the posterior mode, each group's
        correction shrunk towards zero by ``tau^2 / (tau^2 + s^2)`` where its
        data alone determine it to ``s``; without it (None) a group of few
        particles keeps its noise. See `ctf_prior`.
    prior_defocus : float, optional
        The same, in Å, for `group_defocus_offset`.
    bfactor : float or torch.Tensor, optional
        Isotropic B-factor envelope in Å² applied in the microscope transfer
        function, damping high-resolution signal. Scalar (applied to all
        particles) or per-particle tensor. If given, overrides any
        ``"bfactor"`` entry already present in ``ctf_params``. None or 0.0
        means no envelope. Default None.
    scheduler : {"LambdaLR", "OneCycleLR", "CosineAnnealingWarmRestarts", "MultiplicativeLR"}
        LR scheduler applied to the volume optimiser. Default is "LambdaLR".
        ``"OneCycleLR"`` treats ``lr`` as the peak learning rate and decays
        aggressively over the configured run, which is useful for short
        screening jobs (the one-cycle policy of Smith & Topin [2]_).
        ``"CosineAnnealingWarmRestarts"`` is SGDR [1]_.
        ``"MultiplicativeLR"`` builds an ``ExponentialLR`` decaying the LR
        by a factor 0.9999 per step.
    symmetry : str, optional
        Symmetry group to enforce (e.g. "C3", "D2"). None disables symmetry.
    propagation : Propagation, optional
        How the forward model computes the exit wave, including the
        amplitude contrast ratio. The same object the simulator that
        produced the data was built with, when it was simulated. Default
        ``Propagation()``. An unset ``rotate_mode`` is paired with
        ``scattering_model`` (`Propagation.rotation`): ``"surface"`` for the
        single-scatter models and ``"exact"`` for multislice and kinematic,
        neither of which interpolates, and both of which carry gradients to
        the rotations and shifts that `lr_R` and `lr_T` refine.
        ``absorption_model="inelastic_mfp"`` is rejected; absorption comes
        from `alpha` alone.
    optics : Optics, optional
        The aberration engine and phase plate. Default ``Optics()``.
        `Envelopes` and `Camera` are deliberately not accepted: neither can
        be determined from a dataset, so their high-frequency loss is
        absorbed into the reconstructed volume rather than assumed.
    micro_batchsize : int or "auto", optional
        Particles per forward and backward pass within one optimiser step.
        A batch larger than this is split into chunks whose gradients are
        accumulated, each chunk's loss weighted by its share of the batch,
        before the optimisers step once: the same update as the whole batch
        in one pass, to float rounding, in the memory of one chunk. ``"auto"``
        predicts the largest chunk that fits in device memory from probes of
        small chunks on the first step (see
        `specter.ghostbuster._memory.predict_batchsize`), and halves it on a
        PyTorch out-of-memory error, redoing the step; on the CPU the chunk is
        the batch. Default ``"auto"``; None runs each batch in one pass.
    run_dir : str or Path, optional
        Directory to write per-epoch volumes, final volume, and metadata into.
        ``None`` disables all file output.
    halfset_label : str, optional
        Short label (e.g. ``"A"`` or ``"B"``) appended to saved filenames when
        two halfset runs share the same ``run_dir``.

    References
    ----------
    .. [1] Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient
       descent with warm restarts. *International Conference on Learning
       Representations (ICLR)*. https://arxiv.org/abs/1608.03983
    .. [2] Smith, L. N., & Topin, N. (2019). Super-convergence: very fast
       training of neural networks using large learning rates. *Proceedings
       of SPIE*, 11006, 1100612. https://doi.org/10.1117/12.2520589
    """

    def __init__(
        self,
        V: torch.Tensor,
        voxel_size: float,
        quaternions: torch.Tensor,
        translations: torch.Tensor,
        ctf_params: dict[str, torch.Tensor],
        voltage: float,
        dose: float,
        anisomag: torch.Tensor | None = None,
        defocus_offset: torch.Tensor | None = None,
        bfactor: float | torch.Tensor | None = None,
        propagation: Propagation = Propagation(),
        optics: Optics = Optics(),
        lr: float | None = None,
        lr_R: float | None = None,
        lr_T: float | None = None,
        lr_D: float | None = None,
        ctf_groups: torch.Tensor | None = None,
        astigmatism_offset: torch.Tensor | None = None,
        group_defocus_offset: torch.Tensor | None = None,
        cs_offset: torch.Tensor | None = None,
        lr_A: float | None = None,
        lr_M: float | None = None,
        lr_Cs: float | None = None,
        prior_astigmatism: float | tuple[float, float] | None = None,
        prior_defocus: float | None = None,
        lr_decay: float = LR_DECAY,
        scheduler: Scheduler = SCHEDULER,
        kmask: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        fsc_ref: torch.Tensor | str | Path | None = None,
        fsc_mask: torch.Tensor | float | str | Path | None = None,
        cryosparc_ref: torch.Tensor | str | Path | None = None,
        symmetry: str | None = None,
        symmetry_batchsize: int | None = None,
        symmetry_mode: SymmetryMode = "exact",
        micro_batchsize: int | Literal["auto"] | None = "auto",
        tag: str = "untagged",
        run_dir: str | Path | None = None,
        halfset_label: str | None = None,
    ) -> None:
        super().__init__()
        if propagation.absorption_model == "inelastic_mfp":
            raise ValueError(
                "Reconstructor does not support absorption_model='inelastic_mfp': "
                "a reconstructed volume carries no ice and no material labels, so "
                "the per-material absorption field cannot be built from it. Use "
                "'alpha'."
            )

        self._save_hyperparameters(
            Reconstructor.__init__,
            locals(),
            ignore=[
                "V",
                "quaternions",
                "translations",
                "ctf_params",
                "anisomag",
                "ctf_groups",
                "astigmatism_offset",
                "group_defocus_offset",
                "bfactor",
                "kmask",
                "scale",
                "fsc_ref",
                "cryosparc_ref",
                "fsc_mask",
                "run_dir",
                "halfset_label",
            ],
        )
        self._run_dir: Path | None = Path(run_dir) if run_dir is not None else None
        self._halfset_label: str | None = halfset_label
        #: Per-epoch FSC resolutions, accumulated in memory rather than written
        #: to their own file per epoch -- see `results_summary`.
        self._epoch_resolutions: list[dict[str, Any]] = []
        #: The CryoSPARC map against `fsc_ref`, drawn beside every epoch's
        #: curve; neither changes during a run, so it is computed once.
        self._cryosparc_curve: FSCCurve | None = None
        #: Hyperparameters and array-save metadata from `on_fit_start`,
        #: accumulated rather than written to their own `params<suffix>.json`.
        self._extra_params: dict[str, Any] = {}
        #: Loss/lr history from `on_fit_end`, accumulated rather than written
        #: to its own `metrics<suffix>.json`.
        self._final_metrics: dict[str, Any] | None = None

        self._setup_optimization_state(
            lr, lr_R, lr_T, lr_D, lr_decay, scheduler, lr_A, lr_M, lr_Cs
        )
        self._setup_micro_batchsize(micro_batchsize)
        self._setup_symmetry(symmetry, symmetry_batchsize, symmetry_mode)
        self.register_buffer("kmask", kmask)
        self._load_fsc_and_refs(fsc_ref, fsc_mask, cryosparc_ref)

        # model parameters
        self.dose = dose
        self.voxel_size = voxel_size
        self.voltage = voltage
        self._register_volume(V, lr)
        if defocus_offset is None:
            defocus_offset = V.new_zeros(())
        self._register_ctf_params(ctf_params, defocus_offset, lr_D)
        self._register_ctf_refinement(
            ctf_groups,
            astigmatism_offset,
            group_defocus_offset,
            cs_offset,
            prior_astigmatism,
            prior_defocus,
            quaternions.shape[0],
        )
        self._register_pose_params(quaternions, translations, lr_R, lr_T)
        self._register_anisomag_and_scale(anisomag, scale, quaternions.shape[0])

        # imaging models
        # The mode paired with the scattering model; every mode carries
        # gradients to the rotations and shifts.
        propagation = replace(propagation, rotate_mode=propagation.rotation())
        self.propagation = propagation
        self.optics = optics
        self._register_bfactor(bfactor, quaternions.shape[0])
        self._register_support()

    def _register_support(self) -> None:
        """
        The window `forward` applies to the map under ``"exact"`` or ``"surface"``; None otherwise.

        An exact rotation is periodic: density the fit puts in the box's
        corners re-enters the posed volume at the opposite face. The surface
        sampling brings the same density into the image: what projects past
        the image's edge returns at the opposite one, since the image is
        sampled on the box's own frequency grid, and nothing is clipped along
        the beam. For corner density the two give the same image (a blob at
        0.78 of half a 64 box, turned 45 degrees either way, lands on the same
        pixel with the same integrated phase), and a reconstruction through
        either is the same to four decimals windowed or not. Windowed,
        the map is held inside its inscribed sphere, which a particle
        reconstruction occupies anyway. On EMPIAR-10551 (box 432, 5,000
        particles a half, Rytov) the unwindowed fit put 4.1% of its energy
        outside 0.93 of half the box against 1.1%, and predicted the other half's
        images worse by 20.8 nats a particle (99.3% of particles), its
        unmasked half-map FSC 1.988 A against 1.871 A. The simulators do not
        window: there the template is known, and the window would delete its
        density instead of noise. Not a checkpoint field: it is rebuilt from
        the box size.
        """
        support = None
        if self.propagation.rotate_mode in ("exact", "surface"):
            n = int(self.V.shape[-1])
            support = exact_rotation_support(n).to(self.V.device)
            self._warn_beyond_support(n)
        self.register_buffer("support", support, persistent=False)

    def _warn_beyond_support(self, n: int) -> None:
        """
        Warn when the FSC mask reaches past the window's flat region.

        The mask is the caller's statement of where the particle lies. The
        starting map is not checked: in the converged solve it is the run's
        own windowed Adam map, whose taper alone holds about 4% of its
        absolute density.
        """
        mask = self.fsc_mask
        if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != (n,) * 3:
            return
        weight = mask.detach().float().abs().cpu()
        total = float(weight.sum())
        if total == 0.0:
            return
        r = torch.arange(n, dtype=torch.float32) - n // 2
        radius = torch.sqrt(
            r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None] ** 2
        )
        flat = EXACT_SUPPORT_INNER * n / 2
        fraction = float(weight[radius > flat].sum()) / total
        if fraction > _SUPPORT_WARNING_FRACTION:
            warnings.warn(
                f"{fraction:.1%} of fsc_mask lies more than {flat:.0f} voxels "
                "from the centre, where rotate_mode='exact' tapers the map to "
                "zero; the particle may not fit the box.",
                stacklevel=4,
            )

    def _setup_optimization_state(
        self,
        lr: float | None,
        lr_R: float | None,
        lr_T: float | None,
        lr_D: float | None,
        lr_decay: float,
        scheduler: Scheduler,
        lr_A: float | None = None,
        lr_M: float | None = None,
        lr_Cs: float | None = None,
    ) -> None:
        """Configure manual-optimisation mode, per-parameter LRs, and loss logs."""
        rates = [lr, lr_R, lr_T, lr_D, lr_A, lr_M, lr_Cs]
        n_set = sum(l_rate is not None for l_rate in rates)
        if n_set == 0:
            logger.info("Non-optimization mode.")
        elif n_set == 1:
            logger.info("Single parameter optimization mode.")
        else:
            logger.info("Multi-parameter optimization mode.")

        self.lr = lr
        self.lr_R = lr_R
        self.lr_T = lr_T
        self.lr_D = lr_D
        self.lr_A = lr_A
        self.lr_M = lr_M
        self.lr_Cs = lr_Cs
        self.lr_decay = lr_decay
        self.scheduler = scheduler
        self._init_loss_logs()

    def _setup_micro_batchsize(
        self, micro_batchsize: int | Literal["auto"] | None
    ) -> None:
        """Check and store the gradient-accumulation chunk size."""
        if micro_batchsize is not None and micro_batchsize != "auto":
            if (
                not isinstance(micro_batchsize, int)
                or isinstance(micro_batchsize, bool)
                or micro_batchsize < 1
            ):
                raise ValueError(
                    f"micro_batchsize={micro_batchsize!r} must be a positive "
                    "integer, 'auto' or None."
                )
        self.micro_batchsize = micro_batchsize
        #: The chunk size "auto" has settled on; None until its first step.
        self._auto_micro_batchsize: int | None = None
        #: Whether "auto" empties PyTorch's cache before each step.
        self._empty_cache_each_step = False

    def _setup_symmetry(
        self,
        symmetry: str | None,
        symmetry_batchsize: int | None,
        symmetry_mode: SymmetryMode,
    ) -> None:
        """Store symmetry settings and register the symmetry rotation matrices."""
        self.symmetry = symmetry
        self.symmetry_batchsize = symmetry_batchsize
        self.symmetry_mode = symmetry_mode
        if symmetry is not None:
            sym_rot_matrices = get_rotation_matrices(symmetry)
            self.register_buffer("sym_rot_matrices", sym_rot_matrices, persistent=False)

    def _load_fsc_and_refs(
        self,
        fsc_ref: torch.Tensor | str | Path | None,
        fsc_mask: torch.Tensor | float | str | Path | None,
        cryosparc_ref: torch.Tensor | str | Path | None,
    ) -> None:
        """Load fsc_ref/fsc_mask/cryosparc_ref from file paths, if given, and store them."""
        if isinstance(fsc_ref, (str, Path)):
            fsc_ref = read_mrc(fsc_ref)[0]
        if isinstance(fsc_mask, (str, Path)):
            fsc_mask = read_mrc(fsc_mask)[0]
        if isinstance(fsc_mask, torch.Tensor):
            self.register_buffer("fsc_mask", fsc_mask)
        else:
            self.fsc_mask = fsc_mask
        self.fsc_ref = fsc_ref

        if isinstance(cryosparc_ref, (str, Path)):
            cryosparc_ref = read_mrc(cryosparc_ref)[0]
        self.cryosparc_ref = cryosparc_ref

    def _register_volume(self, V: torch.Tensor, lr: float | None) -> None:
        """Register V as a trainable Parameter (lr set) or a fixed buffer."""
        if lr is None:
            self.register_buffer("V", V)
        else:
            self.V = nn.Parameter(V)

    def _register_ctf_params(
        self,
        ctf_params: dict[str, torch.Tensor],
        defocus_offset: torch.Tensor,
        lr_D: float | None,
    ) -> None:
        """Register per-particle CTF parameter buffers and the defocus offset."""
        self.ctf_params = {}
        self._defocus_names: list[str] = []
        for k, v in ctf_params.items():
            v_adjusted = v + defocus_offset if k in ("dfu", "dfv") else v
            self.register_buffer(k, v_adjusted)
            self.ctf_params[k] = getattr(self, k)
            if k in ("dfu", "dfv"):
                # The un-offset value, so :meth:`_ctf` can build the effective
                # defocus from the *current* offset rather than the one this
                # model happened to be constructed with.
                base = torch.as_tensor(v)
                if base.ndim == 0:
                    base = base.unsqueeze(0)
                self.register_buffer(f"_{k}_base", base.clone(), persistent=False)
                self._defocus_names.append(k)
        if lr_D is None:
            self.register_buffer("defocus_offset", defocus_offset)
        else:
            self.defocus_offset = nn.Parameter(defocus_offset)

    def _register_ctf_refinement(
        self,
        ctf_groups: torch.Tensor | None,
        astigmatism_offset: torch.Tensor | None,
        group_defocus_offset: torch.Tensor | None,
        cs_offset: torch.Tensor | None,
        prior_astigmatism: float | tuple[float, float] | None,
        prior_defocus: float | None,
        n_particles: int,
    ) -> None:
        """
        Register the per-group astigmatism and mean defocus and the shared Cs offset.

        Each is a Parameter when its learning rate is set, a buffer when only
        a starting value is given (applied, not refined), and None otherwise,
        in which case the transfer function is built exactly as before.
        """
        refine_groups = self.lr_A is not None or self.lr_M is not None
        grouped = refine_groups or (
            astigmatism_offset is not None or group_defocus_offset is not None
        )
        if grouped:
            if ctf_groups is None:
                raise ValueError(
                    "lr_A, lr_M, astigmatism_offset and group_defocus_offset "
                    "need ctf_groups, each particle's group index."
                )
            groups = torch.as_tensor(ctf_groups).long().flatten()
            if len(groups) != n_particles:
                raise ValueError(
                    f"ctf_groups has {len(groups)} entries for {n_particles} particles."
                )
            if len(groups) and int(groups.min()) < 0:
                raise ValueError("ctf_groups must be non-negative group indices.")
            n_groups = int(groups.max()) + 1 if len(groups) else 0
            self.register_buffer("ctf_groups", groups)
        else:
            self.ctf_groups = None
            n_groups = 0
        self.n_ctf_groups = n_groups

        if (self.lr_A is not None or astigmatism_offset is not None) and (
            "dfang" not in self.ctf_params or not self._defocus_names
        ):
            raise ValueError(
                "Astigmatism refinement needs dfu, dfv and dfang in ctf_params."
            )
        for name, value, lr, shape in (
            ("astigmatism_offset", astigmatism_offset, self.lr_A, (n_groups, 2)),
            ("group_defocus_offset", group_defocus_offset, self.lr_M, (n_groups,)),
            ("cs_offset", cs_offset, self.lr_Cs, ()),
        ):
            if value is None and lr is not None:
                value = torch.zeros(shape)
            if value is None:
                setattr(self, name, None)
                continue
            value = torch.as_tensor(value, dtype=torch.float32).clone()
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"{name} has shape {tuple(value.shape)}; expected {shape}."
                )
            if lr is None:
                self.register_buffer(name, value)
            else:
                setattr(self, name, nn.Parameter(value))
        if self.cs_offset is not None and "cs" not in self.ctf_params:
            raise ValueError("cs_offset needs cs in ctf_params.")

        tau_a: tuple[float, float] | None = None
        if prior_astigmatism is not None:
            tau = torch.as_tensor(prior_astigmatism, dtype=torch.float64).flatten()
            if len(tau) == 1:
                tau = tau.expand(2)
            if len(tau) != 2 or bool((tau <= 0).any()):
                raise ValueError(
                    f"prior_astigmatism={prior_astigmatism!r} must be one or two "
                    "positive standard deviations in Angstrom."
                )
            tau_a = (float(tau[0]), float(tau[1]))
        if prior_defocus is not None and prior_defocus <= 0:
            raise ValueError(f"prior_defocus={prior_defocus} must be positive.")
        self.prior_astigmatism = tau_a
        self.prior_defocus = prior_defocus

    def ctf_prior(self) -> torch.Tensor:
        """
        The Gaussian prior's negative log density on the per-group corrections.

        ``sum_g sum_c d_gc^2 / (2 tau_c^2)``, over the terms that have a prior
        (`prior_astigmatism`, `prior_defocus`); zero without one. It is in
        nats when the data term is a negative log-likelihood in nats;
        `_compute_loss` converts it to the mean-squared-error loss's units.

        Returns
        -------
        torch.Tensor
            Scalar.
        """
        total = self.scale.new_zeros(())
        if self.prior_astigmatism is not None and self.astigmatism_offset is not None:
            tau = self.astigmatism_offset.new_tensor(self.prior_astigmatism)
            total = total + (self.astigmatism_offset**2 / (2 * tau**2)).sum()
        if self.prior_defocus is not None and self.group_defocus_offset is not None:
            total = (
                total
                + (self.group_defocus_offset**2 / (2 * self.prior_defocus**2)).sum()
            )
        return total

    def _has_ctf_prior(self) -> bool:
        return (
            self.prior_astigmatism is not None and self.astigmatism_offset is not None
        ) or (self.prior_defocus is not None and self.group_defocus_offset is not None)

    def _register_pose_params(
        self,
        quaternions: torch.Tensor,
        translations: torch.Tensor,
        lr_R: float | None,
        lr_T: float | None,
    ) -> None:
        """Register rotations/translations as trainable Parameters or fixed buffers."""
        if lr_R is None:
            self.register_buffer("rotations", quaternions)
        else:
            self.rotations = nn.Parameter(quaternions)

        if lr_T is None:
            self.register_buffer("translations", translations)
        else:
            self.translations = nn.Parameter(translations)

    def _register_anisomag_and_scale(
        self,
        anisomag: torch.Tensor | None,
        scale: torch.Tensor | None,
        n_particles: int,
    ) -> None:
        """Register the anisotropic magnification and per-particle scale buffers."""
        if anisomag is None:
            self.anisomag = anisomag
        else:
            self.register_buffer("anisomag", anisomag)

        if scale is None:
            scale = torch.ones(n_particles)
        self.register_buffer("scale", scale)

    def _register_bfactor(
        self, bfactor: float | torch.Tensor | None, n_particles: int
    ) -> None:
        """One B-factor per particle, overriding any in ``ctf_params``, or None."""
        if bfactor is None:
            self.bfactor_per_particle: torch.Tensor | None = None
            return
        b = torch.as_tensor(bfactor, dtype=torch.float32).flatten()
        if len(b) == 1:
            b = b.expand(n_particles).clone()
        self.register_buffer("bfactor_per_particle", b)

    def _ctf(self, idx: torch.Tensor | int | slice) -> CTF:
        """
        The batch's transfer-function terms, with the current defocus offset.

        Built from the refined parameters on every call, so an optimiser
        step on ``defocus_offset`` reaches the forward model, through any
        device move, with nothing to keep in sync.
        """
        offset: torch.Tensor = self.defocus_offset
        if offset.ndim:
            offset = offset[idx]
        params = {}
        for name in self.ctf_params:
            if name in self._defocus_names:
                params[name] = getattr(self, f"_{name}_base")[idx] + offset
            else:
                params[name] = getattr(self, name)[idx]
        if self.astigmatism_offset is not None or self.group_defocus_offset is not None:
            params.update(self._grouped_defocus(idx, offset))
        if self.cs_offset is not None:
            params["cs"] = params["cs"] + self.cs_offset * 1e7  # mm to Angstrom
        return CTF(params)

    def _grouped_defocus(
        self, idx: torch.Tensor | int | slice, offset: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        dfu, dfv and dfang with the per-group mean defocus and astigmatism applied.

        The astigmatism correction acts in each particle's own frame (see
        `astigmatism_offset`): with ``h = (dfu - dfv) / 2`` and the angle
        ``t``, the new half-astigmatism is ``|(h + x, y)|`` and the angle
        ``t + atan2(y, h + x) / 2``.
        """
        assert self.ctf_groups is not None
        groups = self.ctf_groups[idx]
        dfu = self.get_buffer("_dfu_base")[idx]
        dfv = self.get_buffer("_dfv_base")[idx] if "dfv" in self._defocus_names else dfu
        mean = 0.5 * (dfu + dfv) + offset
        half = 0.5 * (dfu - dfv)
        out: dict[str, torch.Tensor] = {}
        if self.group_defocus_offset is not None:
            mean = mean + self.group_defocus_offset[groups]
        if self.astigmatism_offset is not None:
            correction = self.astigmatism_offset[groups]
            along = half + correction[..., 0]
            across = correction[..., 1]
            # Zero astigmatism has no angle, and the gradients of both the
            # length and the angle are 0/0 there: keep both finite.
            flat = (along == 0) & (across == 0)
            along_safe = torch.where(flat, torch.ones_like(along), along)
            half = torch.where(flat, along, torch.hypot(along_safe, across))
            turn = 0.5 * torch.atan2(across, along_safe)
            out["dfang"] = self.get_buffer("dfang")[idx] + torch.rad2deg(turn)
        out["dfu"] = mean + half
        if "dfv" in self._defocus_names:
            out["dfv"] = mean - half
        return out

    def refined_ctf(self) -> dict[str, torch.Tensor]:
        """
        Every particle's transfer-function terms with the current corrections.

        Returns
        -------
        dict of str to torch.Tensor
            The ``ctf_params`` keys, one value per particle, detached and on
            the host: ``dfu``, ``dfv``, ``cs`` in Å and ``dfang`` in degrees,
            as `ctf_params` holds them.
        """
        with torch.no_grad():
            index = torch.arange(len(self.scale), device=self.scale.device)
            return {k: v.detach().cpu() for k, v in self._ctf(index).params.items()}

    def forward(self, idx: torch.Tensor | int | slice) -> torch.Tensor:
        """
        Simulate images for the given particle indices.

        The simulators' chain (`specter.imaging`) run on this module's own
        parameters: noiseless, with no Cc focal spread and no detector. The
        inverse takes no `Envelopes` and no `Camera`; what the data lost to
        them is absorbed into the reconstructed volume rather than assumed.

        Parameters
        ----------
        idx : torch.Tensor, int, or slice
            Indices into the stored rotations/translations/CTF parameters.

        Returns
        -------
        torch.Tensor
            Simulated images, shape (B, H, W).
        """
        return self.images_from_waves(self.exit_waves(idx), idx)

    def exit_waves(self, idx: torch.Tensor | int | slice) -> ExitWave:
        """
        The particles' exit waves from the current map, poses and shifts.

        The first half of `forward`. Nothing in it depends on the transfer
        function, so with the map and poses held fixed a caller refining
        only CTF terms can compute the waves once and pass them to
        `images_from_waves` as often as it likes.

        Parameters
        ----------
        idx : torch.Tensor, int, or slice
            Indices into the stored rotations and translations.

        Returns
        -------
        ExitWave
        """
        quaternions = self.rotations[idx]
        shifts = self.translations[idx]
        if quaternions.ndim < 2:
            quaternions, shifts = quaternions.unsqueeze(0), shifts.unsqueeze(0)
        poses = Poses(quaternions, shifts, torch.arange(len(quaternions)))
        V = self.V if self.support is None else self.V * self.support
        return Specimen(V, self.voxel_size).scatter(
            poses, voltage=self.voltage, **asdict(self.propagation)
        )

    def images_from_waves(
        self, waves: ExitWave, idx: torch.Tensor | int | slice
    ) -> torch.Tensor:
        """
        The second half of `forward`: transfer function, intensity, detection.

        Parameters
        ----------
        waves : ExitWave
            From `exit_waves` for the same ``idx``.
        idx : torch.Tensor, int, or slice
            Indices into the stored CTF parameters.

        Returns
        -------
        torch.Tensor
            Simulated images, shape (B, H, W).
        """
        bfactor = self.bfactor_per_particle
        waves = waves.apply_ctf(
            self._ctf(idx),
            bfactor=None if bfactor is None else bfactor[idx],
            backend=self.optics.aberration_backend,
            lpp_params=self.optics.lpp_params,
            phase_plate=self.optics.phase_plate,
            phase_plate_cuton=self.optics.phase_plate_cuton,
        )
        anisomag = None if self.anisomag is None else self.anisomag[idx]
        return (
            waves.intensity(cc=None)
            .detect(Exposure(self.dose), noise=None, anisomag=anisomag)
            .array
        )

    def _volume_cpu(self) -> torch.Tensor:
        """The map the forward model sees (windowed under exact rotation), on the host."""
        V = self.V.detach() if self.support is None else self.V.detach() * self.support
        return V.cpu().float()

    def symmetrize(self) -> None:
        """Apply the configured point-group symmetry to the current volume in-place."""
        self.V.data = apply_symmetry(
            self.V.data,
            self.sym_rot_matrices,
            batchsize=self.symmetry_batchsize,
            method=self.symmetry_mode,
        )

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], list[LRScheduler]]:
        """
        Build optimizers and LR schedulers for all active parameters.

        Returns
        -------
        tuple
            (optimizers, lr_schedulers) — only the volume optimiser gets a
            scheduler; rotation/translation/defocus optimisers use a fixed LR.

        Notes
        -----
        No weight decay on the pose and defocus parameters. AdamW's default
        (0.01) pulls each one towards zero by ``lr * 0.01 * value`` a step,
        against an Adam step of about ``lr``, so a value settles where the
        two balance, near 100 in its own units whatever the learning rate: a
        defocus offset could not move more than ~100 A from zero.

        Every optimiser is AdamW [2]_, Adam [1]_ with decoupled weight decay.

        References
        ----------
        .. [1] Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic
           optimization. *International Conference on Learning
           Representations (ICLR)*. https://arxiv.org/abs/1412.6980
        .. [2] Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay
           regularization. *International Conference on Learning
           Representations (ICLR)*. https://arxiv.org/abs/1711.05101
        """
        opts, lr_schedulers = self._volume_optimizer()
        if self.lr_R is not None:
            opts.append(AdamW([self.rotations], lr=self.lr_R, weight_decay=0.0))
        if self.lr_T is not None:
            opts.append(AdamW([self.translations], lr=self.lr_T, weight_decay=0.0))
        if self.lr_D is not None:
            opts.append(AdamW([self.defocus_offset], lr=self.lr_D, weight_decay=0.0))
        for param, rate in (
            (self.astigmatism_offset, self.lr_A),
            (self.group_defocus_offset, self.lr_M),
            (self.cs_offset, self.lr_Cs),
        ):
            if rate is not None:
                opts.append(AdamW([param], lr=rate, weight_decay=0.0))
        return opts, lr_schedulers

    def _compute_loss(
        self, out: torch.Tensor, images: torch.Tensor, idx: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the image-domain loss between simulated and experimental images.

        The mean squared error between the images and the prediction, every
        particle weighted equally.

        Parameters
        ----------
        out : torch.Tensor
            Simulated images, shape (B, H, W).
        images : torch.Tensor
            Experimental images, shape (B, H, W).
        idx : torch.Tensor
            Particle indices for this batch.

        Returns
        -------
        torch.Tensor
            Scalar total loss.

        Notes
        -----
        The per-particle scale multiplies the predicted signal about the
        no-specimen level ``dose * voxel_size**2`` (the forward model has no
        camera, so DQE(0) is 1), and every particle's loss counts equally. It
        is a contrast attenuation, not a noise level: weighting the loss by
        it instead (until 2026-10-17) modelled full-strength signal over
        noise of variance ``sigma^2 / scale``, which predicts held-out images
        worse (EMPIAR-10083: pooled held-out FRC 0.0389 against 0.0408 at
        8-4.5 A) although the reconstructed map came out the same.

        The loss is a mean over particles and pixels, and the scale is fixed
        per particle, so the loss of a batch is the mean of its chunks'
        losses weighted by their sizes; `training_step` relies on that to
        split a batch (``micro_batchsize``).
        """
        scale = self.scale[idx]  # (B,)
        level = self.dose * self.voxel_size**2
        out = level + scale[:, None, None] * (out - level)
        loss = mse_loss(out, images)
        if self._has_ctf_prior():
            loss = loss + self._prior_weight(loss, images) * self.ctf_prior()
        return loss

    def _prior_weight(self, loss: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """
        The factor that puts `ctf_prior` on the loss's scale: ``2 sigma^2 / (N P)``.

        The loss is the mean over N particles of P pixels of the squared
        residual; under white Gaussian noise of variance ``sigma^2`` the
        negative log-likelihood of the whole dataset is that mean times
        ``N P / (2 sigma^2)``. Dividing the prior by the same factor makes the
        minimum the posterior mode. ``sigma^2`` is the batch's own mean
        squared residual, detached: in a particle image the signal is a small
        fraction of the noise, so the residual's variance is the noise's to
        that fraction. Each chunk of a batch, and each rank's share, adds the
        prior weighted by its share of the batch (`training_step`), so a step
        counts it once.
        """
        n_pixels = images.shape[-1] * images.shape[-2]
        return 2 * loss.detach() / (len(self.scale) * n_pixels)

    def _log_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """
        Record a batch's loss, summed across ranks under several devices
        (see ``_gather_for_logging``), and return it; the loss the gradient
        comes from stays the rank's share-weighted value, since `_step` sums
        the gradients.
        """
        # Kept on the device: a `.cpu()` here is a sync per step, and with
        # three of them the step ran 270 ms where the same work runs 160 ms
        # asynchronously. The lists are read once, when the epoch's metrics
        # are built.
        logged = self._gather_for_logging(loss).detach()
        self.log_total_loss.append(logged)
        return logged

    def _common_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images, idx = batch
        out = self.forward(idx)
        loss = self._compute_loss(out, images, idx)
        return loss, out, images

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        Run one manual optimisation step.

        Parameters
        ----------
        batch : tuple of torch.Tensor
            (images, indices) from the dataloader.
        batch_idx : int
            Batch index (unused).

        Returns
        -------
        torch.Tensor
            Scalar loss for the current batch, over every rank, detached.

        Notes
        -----
        With ``micro_batchsize`` set, the batch is run in chunks of that
        many particles, each backpropagated with its loss weighted by its
        share of the batch, and the optimisers step once on the summed
        gradient. The loss is a per-particle mean (see `_compute_loss`), so
        the sum is the batch's loss and gradient. Under several devices each
        rank holds a share of the global batch, and its chunks are weighted
        by their share of the global batch, so the gradients summed across
        ranks once, after the last chunk, are the global batch's: the step
        one device takes, to float rounding.
        """
        n = len(batch[1])
        if n == 0:
            return self._idle_step()
        if self.micro_batchsize is None:
            loss, _, _ = self._common_step(batch, batch_idx)
            total = self._batch_total(n)
            if total != n:
                loss = loss * (n / total)
            logged = self._log_loss(loss)
            # The NUFFT adjoints of the backward (surface sampling, anisomag
            # warp) at the converged solver's tolerance: on EMPIAR-13202 100 kV
            # the 3D spreading was 66% of an Adam step's GPU time at 1e-6, and
            # 1e-4 made the step 1.4x faster.
            with nufft.adjoint_tolerance(ADJOINT_TOLERANCE):
                self._optimise(loss)
            return logged
        loss = self._accumulate_with_retry(batch, batch_idx)
        logged = self._log_loss(loss)
        self._step()
        return logged

    def _accumulate_with_retry(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """
        `_accumulate` the batch's gradient; under ``micro_batchsize="auto"``,
        predict the chunk on the first step (`_predict_micro_batchsize`), and
        halve it on an out-of-memory error and redo the batch.

        The chunk size reached is kept for the steps that follow. The halving
        is a fallback for PyTorch's allocation failures only: a failed
        allocation inside cuFINUFFT leaves the CUDA context unusable, and the
        redone batch fails too. PyTorch's cache, grown over many steps, must
        therefore never crowd cuFINUFFT out, and the chunk taken is the
        largest whose peak, grown by `CACHE_GROWTH`, still fits
        (`BatchPrediction.steady_batchsize`), so the cache is never emptied.
        Emptying it before every step instead, with the largest chunk that
        fits once, was slower and held more memory: at a 300 box on an L40
        the steady chunk took 1.10-1.14x less time per step under
        multislice (11 particles against 17) and 1.18-1.29x under trilinear
        Rytov (74 against 113 or 86), with 7-13 GiB lower peaks; a smaller
        chunk runs more efficiently near the memory limit than a larger one
        that must refill the cache. The cache is emptied before each step
        only when even one particle could overfill it, and after any
        halving. The NUFFT plans are kept: a step reuses the same few, and
        rebuilding them doubled the step's time.
        """
        n = len(batch[1])
        while True:
            if self.micro_batchsize == "auto":
                if self._auto_micro_batchsize is None:
                    prediction = self._predict_micro_batchsize(batch, batch_idx)
                    steady = prediction.steady_batchsize()
                    if steady >= 1:
                        self._auto_micro_batchsize = steady
                        self._empty_cache_each_step = False
                    else:
                        self._auto_micro_batchsize = prediction.batchsize
                        self._empty_cache_each_step = prediction.cache_may_overfill(
                            min(prediction.batchsize, n)
                        )
                size = min(self._auto_micro_batchsize, n)
                if self._empty_cache_each_step:
                    torch.cuda.empty_cache()
            else:
                assert isinstance(self.micro_batchsize, int)
                size = self.micro_batchsize
            try:
                return self._accumulate(
                    batch, batch_idx, size, total=self._batch_total(n)
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                if (
                    self.micro_batchsize != "auto"
                    or not out_of_memory(error)
                    or size == 1
                ):
                    raise
            # Outside the `except`, so the failed chunk's graph, which the
            # traceback holds, is already released.
            self._auto_micro_batchsize = max(1, size // 2)
            self._empty_cache_each_step = True
            logger.info(
                f"Out of memory: micro_batchsize now {self._auto_micro_batchsize}"
            )
            # The NUFFT plans hold device buffers of their own.
            nufft.clear_plan_cache()
            if batch[0].is_cuda:
                torch.cuda.empty_cache()

    def _predict_micro_batchsize(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> BatchPrediction:
        """
        The chunk size that fits in device memory, from probes of small chunks.

        The probe accumulates a chunk's gradient while holding two map-sized
        tensors for AdamW's moments, which its first step creates. On the CPU
        the whole batch, unprobed.
        """
        images, idx = batch
        n = len(idx)
        if not self.V.is_cuda:
            return BatchPrediction(n, 0.0, 0.0, 0.0, {})
        held = 2 if self.lr is not None else 0

        def work(b: int) -> None:
            moments = [torch.empty_like(self.V) for _ in range(held)]
            self._accumulate((images[:b], idx[:b]), batch_idx, b)
            del moments

        return predict_batchsize(work, self.V.device, n, label="micro_batchsize")

    def _accumulate(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
        size: int,
        total: int | None = None,
    ) -> torch.Tensor:
        """
        Zero the gradients and accumulate the batch's in chunks of at most ``size``.

        Parameters
        ----------
        batch : tuple of torch.Tensor
            ``(images, indices)``: this rank's particles.
        batch_idx : int
            Batch index, passed through to `_common_step`.
        size : int
            Most particles per chunk.
        total : int, optional
            The particles the loss is a mean over: the global batch, of which
            ``batch`` is this rank's share. Default ``len(batch)``.

        Returns
        -------
        torch.Tensor
            The batch's loss, detached: the chunks' losses weighted by size.
        """
        images, idx = batch
        n = len(idx)
        if total is None:
            total = n
        self._zero_grad()
        losses = []
        # Chunks equal to within one rather than full ones and a short last
        # one, whose allocations do not fit the blocks PyTorch's cache holds
        # for the others (see `ConvergedSolver._batches`).
        k = -(-n // size)
        for chunk in zip(images.tensor_split(k), idx.tensor_split(k), strict=True):
            loss, _, _ = self._common_step(chunk, batch_idx)
            weighted = loss * (len(chunk[1]) / total)
            with nufft.adjoint_tolerance(ADJOINT_TOLERANCE):
                self._backward(weighted)
            losses.append(weighted.detach())
        return torch.stack(losses).sum()

    def _metrics_path_suffix(self) -> str:
        """Filename suffix for saved volumes and figures, from the halfset label."""
        return f"_{self._halfset_label}" if self._halfset_label is not None else ""

    def on_fit_start(self) -> None:
        """Create the run directory and record metadata in memory.

        Rank-0-only under multi-GPU: every replica would otherwise
        race to create/write the same files. The hyperparameters here are not
        written to disk on their own -- ``results_summary()`` folds them into
        the single ``job.json`` a caller writes once this worker has exited
        (see that method's docstring for why: two halfset workers cannot
        safely share one file while training).
        """
        if not self._make_run_dir():
            return
        assert self._run_dir is not None

        saved_arrays: list[str] = []
        kmask = getattr(self, "kmask", None)
        if isinstance(kmask, torch.Tensor):
            torch.save(kmask.detach().cpu(), self._run_dir / "kmask.pt")
            saved_arrays.append("kmask")

        self._extra_params.update(dict(self.hparams))
        if saved_arrays:
            self._extra_params["saved_arrays"] = saved_arrays
        logger.info(f"Run directory: {self._run_dir}")

    def on_fit_end(self) -> None:
        """Save the final reconstructed volume, FSC figure, and training metrics.

        Rank-0-only under multi-GPU: ``self.V`` is already identical
        across replicas at this point (kept in sync by the gradient
        all-reduce in ``_optimise`` every step), so every rank would
        otherwise race to write the same output files.
        """
        # Build metrics first (before v is computed, so they capture all
        # epochs). write=False: kept in memory for results_summary() rather
        # than written to its own metrics<suffix>.json -- see that method.
        self._final_metrics = self._save_metrics(
            include_loss_std=True, include_lr_min=True, write=False
        )

        if self._run_dir is None or not self.is_global_zero:
            return
        suffix = self._metrics_path_suffix()
        v = self._volume_cpu()
        volume_path = self._run_dir / f"volume{suffix}.mrc"
        self._save_volume(v, volume_path)
        logger.info(f"Saved final volume → {volume_path}")

        self._map_to_model_fsc(v, self._run_dir / f"fsc{suffix}.png", f"final{suffix}")
        self._save_refined_ctf(self._run_dir / f"ctf{suffix}.npz")

    def _save_refined_ctf(self, path: Path) -> None:
        """
        Write every particle's refined transfer-function terms, when any were refined.

        One row per particle in this module's order: ``dfu``, ``dfv``, ``cs``
        (Å) and ``dfang`` (degrees), plus the corrections themselves
        (``astigmatism_offset``, ``group_defocus_offset``, ``cs_offset``,
        ``defocus_offset``) and ``ctf_groups`` where they exist.
        """
        if all(rate is None for rate in (self.lr_D, self.lr_A, self.lr_M, self.lr_Cs)):
            return
        import numpy as np

        arrays: dict[str, Any] = {k: v.numpy() for k, v in self.refined_ctf().items()}
        for name in (
            "astigmatism_offset",
            "group_defocus_offset",
            "cs_offset",
            "defocus_offset",
            "ctf_groups",
        ):
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                arrays[name] = value.detach().cpu().numpy()
        np.savez(path, **arrays)
        logger.info(f"Saved refined CTF → {path}")

    def on_train_epoch_end(self) -> None:
        """Enforce symmetry, save per-epoch volume, plot3d preview, and FSC.

        Symmetrisation runs on every rank under multi-GPU -- it mutates
        each replica's local ``V.data`` in place, and skipping it on
        non-zero ranks would desync the replicas for the next epoch. Only
        the file-writing tail below is rank-0-only.
        """
        if self.symmetry is not None:
            self.symmetrize()

        if self._run_dir is None or not self.is_global_zero:
            return

        epoch = self.current_epoch + 1
        suffix = self._metrics_path_suffix()
        v = self._volume_cpu()
        self._save_volume(v, self._run_dir / "epochs" / f"{epoch:03d}{suffix}.mrc")

        self._save_plot3d(v, suffix=suffix, epoch=epoch)
        self._map_to_model_fsc(
            v,
            self._run_dir / "epochs" / f"fsc_{epoch:03d}{suffix}.png",
            f"epoch {epoch}{suffix}",
            epoch=epoch,
        )
        self._record_halfmap_resolutions(epoch)

    def results_summary(self) -> dict[str, Any]:
        """
        Everything a caller should fold into ``job.json`` after this run.

        `on_fit_start`/`on_fit_end` accumulate hyperparameters, final metrics
        and per-epoch resolutions in memory instead of writing
        ``params<suffix>.json``/``metrics<suffix>.json`` per halfset. The
        reason is a run directory is typically on NFS, where ``flock`` does
        not serialise concurrent writers -- it hangs -- so two halfset worker
        processes cannot safely share one file while training. Rather than
        work around that with one small file per epoch (the previous
        approach), each worker holds its own results in memory and a caller
        collects them once training has finished, when there is a single
        writer again: `specter.pipelines._reconstruct._run_single_halfset`
        sends this back to the orchestrator via a multiprocessing `Queue` for
        a gold-standard run; `run_reconstruction` reads it directly off the
        returned model for a single-halfset run, since that path never leaves
        the calling process.

        Returns
        -------
        dict
            Hyperparameters and ``saved_arrays`` at the top level, plus
            ``"metrics"`` (loss/lr history) and ``"resolutions"`` (per-epoch
            FSC entries) where available.

            **Not JSON-serializable as-is**: a hyperparameter may be a tensor
            (``defocus_offset`` is a 0-dim one), so a caller must pass this
            through `specter.jobs._job._serialize_value` before writing it or
            sending it between processes. `specter.jobs.Job.log` does that
            itself; the gold-standard worker has to do it explicitly, because
            pickling a tensor onto a `multiprocessing.Queue` hands over a file
            descriptor the sending process must outlive -- see
            `specter.pipelines._reconstruct._run_single_halfset`.
        """
        summary: dict[str, Any] = dict(self._extra_params)
        if self._final_metrics is not None:
            summary["metrics"] = self._final_metrics
        if self._epoch_resolutions:
            summary["resolutions"] = self._epoch_resolutions
        return summary

    def _mask_for(self, volume: torch.Tensor) -> torch.Tensor | None:
        """
        ``fsc_mask`` as a tensor, when it is one and matches ``volume``'s shape.

        Two ways there is no usable mask, neither of them an error: none was
        given (or a scalar was, which masks nothing), or a ``test_run`` bins
        the volume (``bin_factor``) without binning the mask, so the shapes
        genuinely disagree; a sanity-check run must not die computing a
        diagnostic, which is the whole point of running one first.

        Parameters
        ----------
        volume : torch.Tensor
            The volume the mask would be applied to.

        Returns
        -------
        torch.Tensor or None
            The mask, or None when there isn't a usable one.
        """
        mask = self.fsc_mask
        if not isinstance(mask, torch.Tensor):
            return None
        if tuple(mask.shape) != tuple(volume.shape):
            return None
        return mask

    def _map_to_model_fsc(
        self, v: torch.Tensor, path: Path, label: str, epoch: int | None = None
    ) -> None:
        """
        Draw `v`'s map-to-model FSC and, given an `epoch`, record its resolutions.

        One curve serves the figure and both recorded resolutions, masked and
        unmasked; the CryoSPARC map's curve, when there is one, is computed
        on first use and drawn beside it. Skipped entirely without
        ``fsc_ref`` -- map-to-model is a comparison against a known
        reference, so with no reference there is nothing to report -- and
        when ``fsc_ref``'s shape differs from `v`'s, which is what a
        ``test_run``'s binned volume gives. The masked curve is skipped
        without a usable ``fsc_mask``. None of these is an error, and a
        failure here only logs a warning: a diagnostic must not end a run.

        Parameters
        ----------
        v : torch.Tensor
            The volume, shape ``(Z, Y, X)``.
        path : Path
            Where the figure goes.
        label : str
            `v`'s legend label.
        epoch : int, optional
            One-based epoch number just completed; None records nothing.
        """
        if self._run_dir is None or self.fsc_ref is None:
            return
        if tuple(self.fsc_ref.shape) != tuple(v.shape):
            return
        mask = self._mask_for(v)
        try:
            curve = fsc_curve(
                v, self.fsc_ref, self.voxel_size, MAP_TO_MODEL_FSC_THRESHOLD, mask
            )
            curves, labels = [curve], [label]
            if self.cryosparc_ref is not None:
                if self._cryosparc_curve is None:
                    self._cryosparc_curve = fsc_curve(
                        self.cryosparc_ref,
                        self.fsc_ref,
                        self.voxel_size,
                        MAP_TO_MODEL_FSC_THRESHOLD,
                        mask,
                    )
                curves.append(self._cryosparc_curve)
                labels.append("CryoSPARC")
        # A diagnostic FSC must never fail the run.
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"map-to-model FSC skipped: {exc}")
            return
        save_fsc_figure(path, curves, labels, self.voxel_size)
        if epoch is not None:
            self._epoch_resolutions.append(
                {
                    "epoch": epoch,
                    "halfset": self._halfset_label,
                    "resolution_map_to_model": curve.resolution,
                    "resolution_map_to_model_masked": curve.resolution_masked,
                }
            )

    def _record_halfmap_resolutions(self, epoch: int) -> None:
        """
        Save this epoch's gold-standard half-map FSC, once both halves exist.

        A ``halfset="gold"`` run reconstructs A and B in two *separate* worker
        processes (see `specter.pipelines._reconstruct`), so neither holds the
        other's volume in memory and neither can compute a half-map FSC on its
        own -- which is why, before this, the gold-standard resolution only
        appeared once, after both workers had exited. Both workers do write
        ``epochs/<NNN>_<A|B>.mrc`` into the one shared run directory, so
        whichever finishes epoch N *second* finds its sibling's volume already
        on disk and computes the pair. The one that finishes first finds
        nothing and returns immediately.

        The write is claimed with ``O_CREAT | O_EXCL``, so if both workers
        somehow observe each other's volume they cannot both compute it: the
        loser of the race sees the file exists and skips.

        Parameters
        ----------
        epoch : int
            One-based epoch number just completed.
        """
        if self._run_dir is None or self._halfset_label not in ("A", "B"):
            return

        sibling = "B" if self._halfset_label == "A" else "A"
        epochs_dir = self._run_dir / "epochs"
        sibling_path = epochs_dir / f"{epoch:03d}_{sibling}.mrc"
        if not sibling_path.is_file():
            return

        # Claim the epoch by creating the figure exclusively. Using the artifact
        # itself as the claim avoids a marker file; matplotlib overwrites it below.
        figure_path = epochs_dir / f"fsc_halfmap_{epoch:03d}.png"
        try:
            os.close(os.open(figure_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return

        try:
            own_path = epochs_dir / f"{epoch:03d}_{self._halfset_label}.mrc"
            own, _ = read_mrc(own_path)
            sib, _ = read_mrc(sibling_path)
            # Keep A first regardless of which worker got here second. The FSC
            # is symmetric, so this is for the figure's labelling, not the number.
            volume_a, volume_b = (
                (own, sib) if self._halfset_label == "A" else (sib, own)
            )
            # save_halfmap_fsc_figure swallows its own errors and returns None,
            # which would otherwise leave the empty claim file standing.
            curve = save_halfmap_fsc_figure(
                figure_path,
                volume_a,
                volume_b,
                self.voxel_size,
                fsc_mask=self._mask_for(volume_a),
            )
            if curve is None:
                raise RuntimeError("half-map FSC figure could not be produced")
            resolution, masked = curve.resolution, curve.resolution_masked
            self._epoch_resolutions.append(
                {
                    "epoch": epoch,
                    "resolution_gold_standard": resolution,
                    "resolution_gold_standard_masked": masked,
                    "computed_by_halfset": self._halfset_label,
                }
            )
            logger.info(
                f"Epoch {epoch} gold-standard resolution: {resolution}"
                + (f"  (masked {masked})" if masked is not None else "")
            )
        except Exception as exc:  # noqa: BLE001
            # A diagnostic must never take the run down with it -- the same
            # rule save_fsc_figure follows. Drop the claim so the empty record
            # isn't mistaken for a computed one.
            logger.warning(f"per-epoch half-map FSC skipped: {exc}")
            figure_path.unlink(missing_ok=True)

    def _save_plot3d(self, v: torch.Tensor, suffix: str, epoch: int) -> None:
        """Save a plot3d preview of the current volume. Silently skips on failure."""
        if self._run_dir is None:
            return
        save_plot3d_preview(
            self._run_dir / "epochs" / f"volume_{epoch:03d}{suffix}.png",
            v,
            title=f"Epoch {epoch}{suffix}",
        )
