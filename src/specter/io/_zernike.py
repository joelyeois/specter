"""
RELION's Zernike coefficients to and from specter's aberration terms.

RELION describes every aberration beyond defocus and spherical aberration by
two vectors in the optics block, ``rlnEvenZernike`` and ``rlnOddZernike``. The
polynomials are evaluated at the frequency in 1/Å, corrected for anisotropic
magnification, with no normalisation to a maximum resolution [1]_. specter and
CryoSPARC describe the same phases by single powers of the frequency.

What RELION 5 does with them, from its source
---------------------------------------------
``Zernike::Z_cart``
    ``Z(n, m) = R(n, |m|)(k)`` times ``cos(m phi)`` for m >= 0 and
    ``sin(|m| phi)`` for m < 0, with phi from the image's x axis.
``Zernike::evenIndexToMN``, ``oddIndexToMN``
    The orders `EVEN` and `ODD` below.
``CTF::getCTF``
    The even sum E adds to the phase whose sine is taken,
    ``gamma = -pi lambda dz(phi) k^2 + pi/2 Cs lambda^3 k^4 - phase shift - ... + E``.
``ObservationModel::getPhaseCorrection``
    The odd sum multiplies the image's transform by ``exp(+i O)``, where
    CryoSPARC and specter apply ``exp(-i chi)``.
``TiltHelper::insertTilt``
    Beam tilt t adds ``-2 pi Cs lambda^2 t k^2 (k_x or k_y)`` to O, on top of
    whatever the odd vector holds.

A polynomial of degree four also holds lower powers: Z(4, 0) alone is spherical
aberration, defocus and a phase shift. RELION's own CTF refinement fills all
fifteen coefficients, so reading them takes every power, not the highest alone.

References
----------
.. [1] Zivanov, J., Nakane, T., & Scheres, S. H. W. (2020). Estimation of
   high-order aberrations and anisotropic magnification from cryo-EM data
   sets in *RELION*-3.1. *IUCrJ*, 7(2), 253–267.
   https://doi.org/10.1107/S2052252520000081
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: (n, m) of each even coefficient, in RELION's order.
EVEN = ((0, 0), (2, -2), (2, 0), (2, 2), (4, -4), (4, -2), (4, 0), (4, 2), (4, 4))
#: (n, m) of each odd coefficient.
ODD = ((1, -1), (1, 1), (3, -3), (3, -1), (3, 1), (3, 3))


def zernike_text(rows: np.ndarray) -> list[str]:
    """Rows of coefficients as RELION writes a vector: ``[a,b,c]``."""
    return ["[" + ",".join(f"{v:.8g}" for v in row) + "]" for row in rows]


def read_zernike(values: Any, size: int, name: str, source: str) -> np.ndarray:
    """
    A STAR column of coefficient vectors as an array, shape (N, `size`).

    Shorter vectors are padded with zeros. Coefficients of a higher order than
    specter has terms for are refused unless they are zero.
    """
    text, inverse = np.unique(np.asarray(values, dtype=str), return_inverse=True)
    table = np.zeros((len(text), size))
    for row, entry in zip(table, text, strict=True):
        numbers = [float(v) for v in entry.strip("[] ").split(",") if v.strip()]
        if any(numbers[size:]):
            raise ValueError(
                f"{source}: {name} has {len(numbers)} coefficients. specter reads "
                f"the first {size}, to the {'fourth' if size == 9 else 'third'} "
                "order, and the ones beyond are not zero."
            )
        row[: min(size, len(numbers))] = numbers[:size]
    return table[inverse.reshape(-1)]


def odd_from_trefoil(trefoil1: np.ndarray, trefoil2: np.ndarray) -> np.ndarray:
    """
    specter's trefoil, in rad Å^3, as ``rlnOddZernike``, shape (N, 6).

    Only the (3, +-3) terms are set, ``k^3 sin(3 phi)`` and ``k^3 cos(3 phi)``.
    Beam tilt has columns of its own.
    """
    out = np.zeros((len(trefoil1), len(ODD)))
    out[:, 5], out[:, 2] = trefoil1, trefoil2
    return out


def even_from_tetrafoil(tetrafoil: np.ndarray) -> np.ndarray:
    """
    specter's four fourth-order terms, in rad Å^4, as ``rlnEvenZernike``.

    A pure fourth-power two-fold term is
    ``k^4 cos(2 phi) = (Z(4, 2) + 3 Z(2, 2)) / 4``, and sines likewise. The
    signs come from specter's angle, which runs from the y axis.

    Parameters
    ----------
    tetrafoil : numpy.ndarray
        ``tetrafoil1`` to ``tetrafoil4``, shape (N, 4).

    Returns
    -------
    numpy.ndarray
        Shape (N, 9).
    """
    out = np.zeros((len(tetrafoil), len(EVEN)))
    cos2, sin2 = -tetrafoil[:, 0], tetrafoil[:, 1]
    out[:, 7], out[:, 3] = cos2 / 4, 3 * cos2 / 4
    out[:, 5], out[:, 1] = sin2 / 4, 3 * sin2 / 4
    out[:, 8], out[:, 4] = tetrafoil[:, 2], -tetrafoil[:, 3]
    return out


def _ratio(coma: np.ndarray, per_tilt: np.ndarray) -> np.ndarray:
    """The sine of the beam tilt that gives a coma, zero where there is none."""
    if np.any(per_tilt[coma != 0] == 0):
        raise ValueError(
            "the file describes a coma, which specter expresses as a beam tilt, "
            "but the spherical aberration is zero."
        )
    return np.divide(coma, per_tilt, out=np.zeros_like(coma), where=coma != 0)


def apply_even(ctf: dict[str, np.ndarray], even: np.ndarray, wavelength: float) -> None:
    """
    Add what ``rlnEvenZernike`` describes to specter's terms, in place.

    Parameters
    ----------
    ctf : dict of str to numpy.ndarray
        ``dfu``, ``dfv``, ``cs`` (Å), ``dfang`` (degrees), ``phaseshift``,
        ``tiltx``, ``tilty`` (radians) and ``tetrafoil1`` to ``tetrafoil4`` (rad Å^4), (N,) each.
    even : numpy.ndarray
        Shape (N, 9).
    wavelength : float
        In Å.
    """
    c = {nm: even[:, i] for i, nm in enumerate(EVEN)}
    per_defocus = np.pi * wavelength
    # k^0, which the phase shift enters with a minus sign.
    ctf["phaseshift"] = ctf["phaseshift"] - (c[0, 0] - c[2, 0] + c[4, 0])
    # k^2, which defocus enters with a minus sign.
    mean = 0.5 * (ctf["dfu"] + ctf["dfv"])
    mean = mean - (2 * c[2, 0] - 6 * c[4, 0]) / per_defocus
    cos2 = (c[2, 2] - 3 * c[4, 2]) / per_defocus
    sin2 = (c[2, -2] - 3 * c[4, -2]) / per_defocus
    half = 0.5 * (ctf["dfu"] - ctf["dfv"])
    turn = 2 * np.deg2rad(ctf["dfang"])
    x, y = half * np.cos(turn) - cos2, half * np.sin(turn) - sin2
    moved = (cos2 != 0) | (sin2 != 0)
    # An axis is the same at 180 degrees more: keep to the turn it was given in.
    change = np.rad2deg(np.arctan2(y, x)) / 2 - ctf["dfang"]
    change -= 180 * np.round(change / 180)
    ctf["dfang"] = np.where(moved, ctf["dfang"] + change, ctf["dfang"])
    half = np.where(moved, np.hypot(x, y), half)
    ctf["dfu"], ctf["dfv"] = mean + half, mean - half
    # k^4.
    recorded = ctf["cs"]
    ctf["cs"] = recorded + 12 * c[4, 0] / (np.pi * wavelength**3)
    # A beam tilt's phase is tilt times Cs, and RELION takes the recorded Cs.
    for name in ("tiltx", "tilty"):
        sine = np.sin(ctf[name])
        ctf[name] = np.where(
            c[4, 0] == 0, ctf[name], np.arcsin(_ratio(sine * recorded, ctf["cs"]))
        )
    ctf["tetrafoil1"] = ctf["tetrafoil1"] - 4 * c[4, 2]
    ctf["tetrafoil2"] = ctf["tetrafoil2"] + 4 * c[4, -2]
    ctf["tetrafoil3"] = ctf["tetrafoil3"] + c[4, 4]
    ctf["tetrafoil4"] = ctf["tetrafoil4"] - c[4, -4]


def apply_odd(
    ctf: dict[str, np.ndarray], odd: np.ndarray, wavelength: float
) -> np.ndarray:
    """
    Add what ``rlnOddZernike`` describes to specter's terms, in place.

    Parameters
    ----------
    ctf : dict of str to numpy.ndarray
        ``cs`` (Å), ``tiltx``, ``tilty`` (radians, specter's sign), ``trefoil1``
        and ``trefoil2`` (rad Å^3), (N,) each.
    odd : numpy.ndarray
        Shape (N, 6), as the file has it: without the beam tilt's columns.
    wavelength : float
        In Å.

    Returns
    -------
    numpy.ndarray
        The image shift in Å its first-order part amounts to, shape (N, 2),
        added to an image's shift where the magnification is corrected.
    """
    c = {nm: odd[:, i] for i, nm in enumerate(ODD)}
    coma = 2 * np.pi * wavelength**2 * ctf["cs"]
    for name, third in (("tiltx", c[3, 1]), ("tilty", c[3, -1])):
        if np.any(third):
            ctf[name] = np.arcsin(np.sin(ctf[name]) + _ratio(3 * third, coma))
    ctf["trefoil1"] = ctf["trefoil1"] + c[3, 3]
    ctf["trefoil2"] = ctf["trefoil2"] + c[3, -3]
    first = np.stack([c[1, 1] - 2 * c[3, 1], c[1, -1] - 2 * c[3, -1]], axis=1)
    return first / (2 * np.pi)
