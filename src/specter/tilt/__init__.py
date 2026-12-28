"""
Tilt-series geometry, shared by the forward model
(:class:`~specter.imaging.TiltSeries`) and the inverse
problem (:class:`~specter.ghostbuster.TomogramReconstructor`), plus AreTomo3
tilt-geometry file I/O.

Split across:
    _geometry.py  - pure functions of shape/pose: tilt-coverage sizing,
                     reflect-padding, cosine tapering, the rotated-corner
                     Z-extent used for multislice depth + defocus-shift
                     correction.
    _aretomo3.py   - AreTomo3 .aln/.xf/global-shifts CSV parsing into
                      quaternions/translations, and writing a simulated
                      series' geometry in AreTomo3's and IMOD's formats.
"""

from ._aretomo3 import (
    aretomo3_defocus_hand,
    read_aretomo3_aln,
    read_aretomo3_ctf,
    read_aretomo3_global_shifts,
    read_aretomo3_xf,
    tilt_to_quaternions,
    write_tilt_geometry,
)
from ._geometry import (
    apply_volume_cosine_taper,
    beam_tilt_angles,
    estimate_max_allowed_nxy,
    estimate_max_allowed_tilt_deg,
    estimate_required_extent,
    estimate_required_nxy,
    infer_max_tilt_from_inputs,
    nz_tilt_for_pose,
    pad_volume_xy_for_tilt,
    turn_to_tilt_axis,
    volume_shape_for_tilt,
)

__all__ = [
    "apply_volume_cosine_taper",
    "aretomo3_defocus_hand",
    "estimate_max_allowed_nxy",
    "estimate_max_allowed_tilt_deg",
    "estimate_required_extent",
    "estimate_required_nxy",
    "beam_tilt_angles",
    "infer_max_tilt_from_inputs",
    "nz_tilt_for_pose",
    "pad_volume_xy_for_tilt",
    "read_aretomo3_aln",
    "read_aretomo3_ctf",
    "read_aretomo3_global_shifts",
    "read_aretomo3_xf",
    "tilt_to_quaternions",
    "turn_to_tilt_axis",
    "volume_shape_for_tilt",
    "write_tilt_geometry",
]
