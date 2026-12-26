"""
One interface to a particle set's metadata, CryoSPARC ``.cs`` or RELION ``.star``.

The refinements change some of a file's values and keep the rest of it as it
was, so what they need is the file itself, with a way to write specter's
values back into it, rather than the values a reader takes from it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import roma
import starfile
import torch
from cryosparc.dataset import Dataset

from ._common import ParticleParameters
from ._cryosparc import (
    extract_parameters_from_csfile,
    write_aberrations_to_dataset,
    write_poses_to_dataset,
)
from ._relion import (
    OPTICS_ONLY,
    _merge_optics,
    extract_parameters_from_starfile,
    group_optics,
)
from ._zernike import even_from_tetrafoil, odd_from_trefoil, read_zernike, zernike_text

#: What an old single-block file holds per particle and RELION now per group.
_OPTICS_COLUMNS = (
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnImagePixelSize",
    "rlnImageSize",
    "rlnImageDimensionality",
)
_FOURTH = tuple(f"tetrafoil{i}" for i in range(1, 5))


def extract_particle_parameters(
    path: str | Path,
    halfset: Literal["A", "B", "all"] = "all",
    n_particles: int | None = None,
) -> ParticleParameters:
    """
    Poses, shifts and CTF terms of a ``.cs`` or ``.star`` file's particles.

    Parameters
    ----------
    path : str or Path
        The file; its suffix says which reader takes it.
    halfset : {"A", "B", "all"}, optional
        Half-set to return. Default all.
    n_particles : int, optional
        Keep only the first this many, after the half-set.

    Returns
    -------
    ParticleParameters
        As `extract_parameters_from_csfile` and
        `extract_parameters_from_starfile` return it.
    """
    if str(path).endswith(".star"):
        return extract_parameters_from_starfile(
            str(path), halfset=halfset, n_particles=n_particles
        )
    if str(path).endswith(".cs"):
        return extract_parameters_from_csfile(
            str(path), halfset=halfset, n_particles=n_particles
        )
    raise ValueError(f"{path}: expected a .cs or .star file")


class ParticleFile(Protocol):
    """
    A particle file whose values can be replaced, and the rest kept.

    Attributes
    ----------
    suffix : str
        ``".cs"`` or ``".star"``.
    """

    suffix: str

    def __len__(self) -> int: ...

    def halves(self) -> np.ndarray | None:
        """The half-set label of every row, or None where the file has none."""
        ...

    def names_images(self) -> bool:
        """Whether the file says which image each row is."""
        ...

    def image_shift(self) -> np.ndarray:
        """The image shift recorded apart from the origins, in Å, (N, 2)."""
        ...

    def recorded(self) -> dict[str, bool]:
        """Whether beam tilt, trefoil and tetrafoil are recorded at all."""
        ...

    def write_defocus(
        self, rows: np.ndarray, dfu: np.ndarray, dfv: np.ndarray, dfang: np.ndarray
    ) -> None:
        """Replace defocus (Å) and its angle (degrees) in `rows`."""
        ...

    def write_aberrations(
        self,
        rows: np.ndarray,
        ctf_params: Mapping[str, np.ndarray],
        image_shift: np.ndarray,
        terms: Collection[str],
    ) -> None:
        """Replace `terms` in `rows`, and add to the image shift, in Å."""
        ...

    def write_poses(
        self, rows: np.ndarray, quaternions: torch.Tensor, shifts: torch.Tensor
    ) -> None:
        """Replace the poses in `rows` by poses as the readers return them."""
        ...

    def save(self, path: str | Path) -> None:
        """Write the file."""
        ...


def open_particle_file(path: str | Path) -> ParticleFile:
    """
    Open a ``.cs`` or ``.star`` particle file for changing.

    Parameters
    ----------
    path : str or Path
        The file, which is read and not written to.

    Returns
    -------
    ParticleFile
    """
    if str(path).endswith(".star"):
        return _StarParticles(str(path))
    if str(path).endswith(".cs"):
        return _CSParticles(str(path))
    raise ValueError(f"{path}: expected a .cs or .star file")


class _CSParticles:
    """`ParticleFile` for CryoSPARC."""

    suffix = ".cs"

    def __init__(self, path: str) -> None:
        self.dataset: Any = Dataset.load(path)

    def __len__(self) -> int:
        return len(self.dataset)

    def halves(self) -> np.ndarray | None:
        if "alignments3D/split" not in self.dataset:
            return None
        return np.asarray(self.dataset["alignments3D/split"])

    def names_images(self) -> bool:
        return "blob/idx" in self.dataset

    def image_shift(self) -> np.ndarray:
        return np.asarray(self.dataset["ctf/shift_A"])

    def recorded(self) -> dict[str, bool]:
        columns = {
            "beam_tilt": "tilt_A",
            "trefoil": "trefoil_A",
            "tetrafoil": "tetra_A",
        }
        return {k: bool(self.dataset[f"ctf/{v}"].any()) for k, v in columns.items()}

    def write_defocus(
        self, rows: np.ndarray, dfu: np.ndarray, dfv: np.ndarray, dfang: np.ndarray
    ) -> None:
        self.dataset["ctf/df1_A"][rows] = dfu
        self.dataset["ctf/df2_A"][rows] = dfv
        self.dataset["ctf/df_angle_rad"][rows] = np.deg2rad(dfang)

    def write_aberrations(
        self,
        rows: np.ndarray,
        ctf_params: Mapping[str, np.ndarray],
        image_shift: np.ndarray,
        terms: Collection[str],
    ) -> None:
        write_aberrations_to_dataset(self.dataset, rows, ctf_params, image_shift, terms)

    def write_poses(
        self, rows: np.ndarray, quaternions: torch.Tensor, shifts: torch.Tensor
    ) -> None:
        write_poses_to_dataset(self.dataset, rows, quaternions, shifts)

    def save(self, path: str | Path) -> None:
        self.dataset.save(str(path))


class _StarParticles:
    """
    `ParticleFile` for RELION.

    Holds one table with the optics values of every particle. They are
    collapsed to optics groups again on saving, since the two half-sets of a
    group may by then differ. ``specterExposureGroup`` keeps the group each
    particle came from, so that a later refinement still finds it whole.
    """

    suffix = ".star"

    def __init__(self, path: str) -> None:
        self.path: str = path
        data = starfile.read(path)
        self.others: dict[str, Any] = {}
        if isinstance(data, dict):
            optics, particles = data["optics"], data["particles"]
            self.others = {
                k: v for k, v in data.items() if k not in ("optics", "particles")
            }
            self.optics: list[str] = [
                c
                for c in optics.columns
                if c not in ("rlnOpticsGroup", "rlnOpticsGroupName")
            ]
            self.table: pd.DataFrame = _merge_optics(particles, optics)
            in_particles = [c for c in self.optics if c in particles.columns]
            self.optics = [c for c in self.optics if c not in in_particles]
        else:
            self.table = data.copy()
            self.optics = [
                c for c in (*_OPTICS_COLUMNS, *OPTICS_ONLY) if c in self.table.columns
            ]
        if (
            "rlnOpticsGroup" in self.table.columns
            and "specterExposureGroup" not in self.table.columns
        ):
            self.table["specterExposureGroup"] = self.table["rlnOpticsGroup"]
        self._plain = not {"rlnEvenZernike", "rlnOddZernike"} & set(self.table.columns)

    def __len__(self) -> int:
        return len(self.table)

    def halves(self) -> np.ndarray | None:
        if "rlnRandomSubset" not in self.table.columns:
            return None
        return self.table["rlnRandomSubset"].to_numpy()

    def names_images(self) -> bool:
        return "rlnImageName" in self.table.columns

    def image_shift(self) -> np.ndarray:
        # RELION has no such column: it is part of the origins.
        return np.zeros((len(self), 2))

    def recorded(self) -> dict[str, bool]:
        ctf = extract_parameters_from_starfile(self.path).ctf_params
        names = {
            "beam_tilt": ("tiltx", "tilty"),
            "trefoil": ("trefoil1", "trefoil2"),
            "tetrafoil": _FOURTH,
        }
        return {k: any(bool(ctf[n].any()) for n in v) for k, v in names.items()}

    def _separate(self) -> None:
        """
        Write each term in the columns that are its own, for every particle.

        RELION's coefficients also hold parts of defocus, spherical aberration,
        phase shift, beam tilt and the origin. A new value for one term could
        not be written without disturbing the rest until those are in place.
        """
        if self._plain:
            return
        found = extract_parameters_from_starfile(self.path)
        ctf = {k: v.double().numpy() for k, v in found.ctf_params.items()}
        table = self.table
        table["rlnSphericalAberration"] = ctf["cs"] / 1e7
        table["rlnPhaseShift"] = np.rad2deg(ctf["phaseshift"])
        table["rlnBeamTiltX"], table["rlnBeamTiltY"] = (
            -1e3 * ctf["tiltx"],
            -1e3 * ctf["tilty"],
        )
        table["rlnOddZernike"] = zernike_text(
            odd_from_trefoil(ctf["trefoil1"], ctf["trefoil2"])
        )
        table["rlnEvenZernike"] = zernike_text(
            even_from_tetrafoil(np.stack([ctf[n] for n in _FOURTH], 1))
        )
        self._in_optics(
            "rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike"
        )
        everyone = np.arange(len(self))
        self._plain = True
        self.write_defocus(everyone, ctf["dfu"], ctf["dfv"], ctf["dfang"])
        self._write_origins(everyone, found.translations_angstrom)

    def _in_optics(self, *columns: str) -> None:
        self.optics += [c for c in columns if c not in self.optics]

    def _set(self, column: str, rows: np.ndarray, values: Any) -> None:
        """Replace a column's entries in `rows`; the others are zero if it is new."""
        old = (
            self.table[column].to_numpy(dtype=np.float64).copy()
            if column in self.table.columns
            else np.zeros(len(self))
        )
        old[rows] = values
        self.table[column] = old

    def write_defocus(
        self, rows: np.ndarray, dfu: np.ndarray, dfv: np.ndarray, dfang: np.ndarray
    ) -> None:
        self._separate()
        self._set("rlnDefocusU", rows, dfu)
        self._set("rlnDefocusV", rows, dfv)
        self._set("rlnDefocusAngle", rows, dfang)

    def _set_vector(
        self, column: str, rows: np.ndarray, vectors: np.ndarray, size: int
    ) -> None:
        old = np.zeros((len(self), size))
        if column in self.table.columns:
            old = read_zernike(self.table[column], size, column, self.path)
        old[rows] = vectors
        self.table[column] = zernike_text(old)
        self._in_optics(column)

    def write_aberrations(
        self,
        rows: np.ndarray,
        ctf_params: Mapping[str, np.ndarray],
        image_shift: np.ndarray,
        terms: Collection[str],
    ) -> None:
        self._separate()
        p = {k: np.asarray(v, dtype=np.float64) for k, v in ctf_params.items()}
        if "beam_tilt" in terms:
            self._set("rlnBeamTiltX", rows, -1e3 * p["tiltx"])
            self._set("rlnBeamTiltY", rows, -1e3 * p["tilty"])
            self._in_optics("rlnBeamTiltX", "rlnBeamTiltY")
            for c, name in enumerate(("rlnOriginXAngst", "rlnOriginYAngst")):
                recorded = self.table[name].to_numpy(dtype=np.float64)[rows]
                # An origin moves the image the other way from a shift of it.
                self._set(name, rows, recorded - image_shift[:, c])
        if "trefoil" in terms:
            odd = odd_from_trefoil(p["trefoil1"], p["trefoil2"])
            self._set_vector("rlnOddZernike", rows, odd, 6)
        if "tetrafoil" in terms:
            even = even_from_tetrafoil(np.stack([p[n] for n in _FOURTH], 1))
            self._set_vector("rlnEvenZernike", rows, even, 9)

    def _write_origins(self, rows: np.ndarray, shifts: torch.Tensor) -> None:
        """Origins from shifts as the reader returns them, magnification corrected."""
        found = extract_parameters_from_starfile(self.path).anisomag
        origins = shifts.detach().cpu().double()
        if found is not None:
            matrix = found[torch.as_tensor(rows)].double()
            origins = torch.linalg.solve(matrix, origins[..., None])[..., 0]
        for c, name in enumerate(("rlnOriginXAngst", "rlnOriginYAngst")):
            self._set(name, rows, origins[:, c].numpy())
        self.table = self.table.drop(
            columns=[c for c in ("rlnOriginX", "rlnOriginY") if c in self.table.columns]
        )

    def write_poses(
        self, rows: np.ndarray, quaternions: torch.Tensor, shifts: torch.Tensor
    ) -> None:
        self._separate()
        R = roma.unitquat_to_rotmat(quaternions.detach().cpu().double())
        euler = roma.rotmat_to_euler("ZYZ", R, degrees=True).numpy()
        for c, name in enumerate(("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")):
            self._set(name, rows, euler[:, c])
        self._write_origins(rows, shifts)

    def save(self, path: str | Path) -> None:
        optics, groups = group_optics(self.table[self.optics])
        particles = self.table.drop(
            columns=[*self.optics, "rlnOpticsGroup"], errors="ignore"
        )
        particles["rlnOpticsGroup"] = groups
        blocks = {**self.others, "optics": optics, "particles": particles}
        starfile.write(blocks, str(path), overwrite=True)
