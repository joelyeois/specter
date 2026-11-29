"""
Refinement of imaging parameters against a fixed map.

`specter refine ctf` fits per-group corrections to the transfer function
(mean defocus and astigmatism, per micrograph, per exposure group, or
globally) for each gold-standard half against that half's own map, accepts
them only if held-out particles are predicted better, and writes a CryoSPARC
``.cs`` file with the corrected values.
"""

from ._ctf import (
    GroupFit,
    Scorer,
    accept_test,
    astigmatism_components,
    components_for,
    design_points,
    estimate_noise,
    fit_groups,
    fit_groups_in_rounds,
    from_astigmatism_components,
    offset_ctf,
    quadratic_minimum,
    score_offsets,
    shrink_halves,
    write_ctf_csfile,
)

__all__ = [
    "GroupFit",
    "Scorer",
    "accept_test",
    "astigmatism_components",
    "components_for",
    "design_points",
    "estimate_noise",
    "fit_groups",
    "fit_groups_in_rounds",
    "from_astigmatism_components",
    "offset_ctf",
    "quadratic_minimum",
    "score_offsets",
    "shrink_halves",
    "write_ctf_csfile",
]
