"""
Refinement of imaging parameters against a fixed map.

`specter refine ctf` fits per-group corrections to the transfer function
(spherical aberration and defocus globally, then mean defocus and
astigmatism per micrograph, per exposure group, or globally) for each gold-standard half against that half's own map, accepts
them only if held-out particles are predicted better, and writes a CryoSPARC
``.cs`` file with the corrected values.
"""

from ._ctf import (
    NAXES,
    GroupFit,
    Scorer,
    accept_test,
    astigmatism_components,
    axis_steps,
    components_for,
    design_points,
    estimate_noise,
    fit_groups,
    fit_groups_in_rounds,
    from_astigmatism_components,
    offset_ctf,
    quadratic_fit,
    quadratic_minimum,
    score_offsets,
    shrink_halves,
    write_ctf_csfile,
)

__all__ = [
    "NAXES",
    "GroupFit",
    "Scorer",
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
