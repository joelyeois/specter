"""Derive simulation configs that match real data -- see `specter match particles` and `specter match tiltseries`.

The pieces: `_images` loads the experimental particles a refinement file
refers to, in its order; `_metrics` compares a simulated stack with them at
matched poses; `_report` renders the comparison; `_toml` writes the derived
config. `specter.pipelines.run_match` drives them. `_tilt_images` measures a
tilt series, and `_crowding` how crowded its specimen is, for
`specter.pipelines.run_match_tiltseries`.
"""

from __future__ import annotations

from ._crowding import back_project, filler_from_contrast, specimen_contrast
from ._images import load_experimental_images
from ._metadata import recorded_box, rescale_metadata
from ._metrics import (
    BAND_LABELS,
    BANDS,
    MatchedPoseSNR,
    PoseAlignmentResult,
    ProbeChoice,
    TwinResult,
    annulus_std_per_particle,
    annulus_std_profile,
    band_power_ratio,
    choose_probe,
    edge_band_means,
    matched_index_correlation,
    matched_pose_snr,
    radial_power_spectra,
    twin_test,
    water_ring_excess,
)
from ._report import MatchReport, render_report
from ._tilt_images import (
    LossLaw,
    Mdoc,
    SlabThickness,
    detected_dose_from_noise,
    fit_loss_law,
    mean_counts,
    read_defocus,
    read_mdoc,
    slab_thickness,
)
from ._toml import dumps as dumps_toml

__all__ = [
    "BANDS",
    "BAND_LABELS",
    "LossLaw",
    "MatchReport",
    "MatchedPoseSNR",
    "Mdoc",
    "PoseAlignmentResult",
    "ProbeChoice",
    "SlabThickness",
    "TwinResult",
    "annulus_std_per_particle",
    "annulus_std_profile",
    "back_project",
    "band_power_ratio",
    "detected_dose_from_noise",
    "dumps_toml",
    "edge_band_means",
    "filler_from_contrast",
    "fit_loss_law",
    "load_experimental_images",
    "matched_index_correlation",
    "matched_pose_snr",
    "mean_counts",
    "read_defocus",
    "read_mdoc",
    "slab_thickness",
    "choose_probe",
    "radial_power_spectra",
    "recorded_box",
    "render_report",
    "rescale_metadata",
    "specimen_contrast",
    "twin_test",
    "water_ring_excess",
]
