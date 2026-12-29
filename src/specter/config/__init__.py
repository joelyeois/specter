"""TOML-driven config dataclasses for every `specter` pipeline, plus loading/validation."""

from __future__ import annotations

from ._ctf_refinement import CTF_REFINEMENT_HELP, CTFRefinementConfig
from ._ice import ICE_CACHE_HELP, IceCacheConfig
from ._loader import (
    DEPRECATED_CONFIG_ALIASES,
    deprecated_aliases,
    RENAMED_CONFIG_KEYS,
    ConfigT,
    apply_overrides,
    load_config,
)
from ._match import (
    MATCH_HELP,
    TILT_SERIES_MATCH_HELP,
    MatchConfig,
    TiltSeriesMatchConfig,
)
from ._micrograph import MICROGRAPH_HELP, MicrographConfig
from ._particle import (
    PARTICLE_STACK_HELP,
    ParticleStackConfig,
    particle_structures,
)
from ._pose_refinement import POSE_REFINEMENT_HELP, PoseRefinementConfig
from ._potential import POTENTIAL_HELP, PotentialConfig
from ._paths import (
    PDB_CACHE_ENV_VAR,
    REPO_ROOT,
    PROJECT_MARKER,
    default_output_dir,
    default_pdb_cache_dir,
    ensure_project_root,
    find_specter_project_root,
)
from ._reconstruction import (
    RECONSTRUCTION_HELP,
    ReconstructionConfig,
    cryosparc_ref_for_halfset,
    parse_cryosparc_ref,
)
from ._scalar_range import ScalarOrRange, parse_scalar_or_range
from ._tiltseries import TILT_SERIES_HELP, TiltSeriesConfig, tilt_series_angles
from ._tomogram import TOMOGRAM_HELP, TomogramConfig
from ._tomogram_reconstruction import (
    TOMOGRAM_RECONSTRUCTION_HELP,
    TomogramReconstructionConfig,
)
from ._validation import validate_config

__all__ = [
    "CTF_REFINEMENT_HELP",
    "CTFRefinementConfig",
    "ICE_CACHE_HELP",
    "MATCH_HELP",
    "MatchConfig",
    "MICROGRAPH_HELP",
    "PARTICLE_STACK_HELP",
    "particle_structures",
    "PDB_CACHE_ENV_VAR",
    "POSE_REFINEMENT_HELP",
    "PoseRefinementConfig",
    "POTENTIAL_HELP",
    "RECONSTRUCTION_HELP",
    "DEPRECATED_CONFIG_ALIASES",
    "deprecated_aliases",
    "RENAMED_CONFIG_KEYS",
    "REPO_ROOT",
    "PROJECT_MARKER",
    "TILT_SERIES_HELP",
    "TILT_SERIES_MATCH_HELP",
    "tilt_series_angles",
    "TOMOGRAM_HELP",
    "TOMOGRAM_RECONSTRUCTION_HELP",
    "ConfigT",
    "IceCacheConfig",
    "MicrographConfig",
    "ParticleStackConfig",
    "PotentialConfig",
    "ReconstructionConfig",
    "ScalarOrRange",
    "TiltSeriesConfig",
    "TiltSeriesMatchConfig",
    "TomogramConfig",
    "TomogramReconstructionConfig",
    "apply_overrides",
    "cryosparc_ref_for_halfset",
    "default_output_dir",
    "default_pdb_cache_dir",
    "ensure_project_root",
    "find_specter_project_root",
    "load_config",
    "parse_cryosparc_ref",
    "parse_scalar_or_range",
    "validate_config",
]
