"""TomogramConfig: parameters for tomogram specimen generation."""

from __future__ import annotations

from dataclasses import dataclass

from ._common_fields import (
    monomer_library_path_setting,
    pdb_cache_dir_setting,
    job_id_setting,
    output_dir_setting,
    project_setting,
    seed_setting,
)
from ._field import help_of, setting
from typing import Any, ClassVar, Literal

from ._scalar_range import ScalarOrRange
from specter.options import ScatteringFactors, TiltAxis


@dataclass
class TomogramConfig:
    """Parameters for tomogram specimen generation, loaded from a TOML
    config file.

    Drives `specter.specimen.tomogram.TomogramSpecimenGenerator`, the ONE
    generator behind `specter build tomogram` -- an optional composited
    organic membrane (`membrane`), optional scattered filament species
    (`filaments`/`actin`), and densely packed protein species
    (`targets`/`filler`, region-gated to `location: "cytosol"|"lumen"` when
    a membrane is present, otherwise everywhere is "cytosol" -- see
    `TomogramSpecimenGenerator`'s own module docstring). Generation order
    is membranes, then filaments, then protein fill; each stage avoids the
    previous ones' placements. Renders every placed instance's real
    scattering potential (always Shtyrov-parameterized, `PotentialBuilder`'s
    own default) and saves the assembled volume as .mrc (directly usable as
    `TiltSeriesConfig.volume_path`) plus one copick-style .ndjson pick file
    per species.

    Any combination of membrane/filaments/targets/filler is valid as long
    as at least one is non-empty.
    """

    # --- Specimen ---
    # One dict per target species, e.g. {"pdb_source": "6qzp", "n_copies":
    # 15}. "pdb_source" and "n_copies" required; "location" optional
    # ("cytosol"|"lumen", default "cytosol" -- only meaningful when
    # `membrane` is set, otherwise there's no "lumen" to place into). Placed
    # FIRST within its location, at this exact count, always exported to
    # picks. In TOML, provide as [[targets]] tables.
    targets: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Target protein species to pack (TOML-only, [[targets]] "
            "tables), each {'pdb_source': <code or path>, 'n_copies': <exact "
            "instance count>, 'location': 'cytosol'|'lumen' (optional, default "
            "'cytosol' -- only meaningful when [[membrane]] is set)}. Placed FIRST "
            "within its location, at this exact count, always exported to picks."
        ),
    )
    # One dict per filler species, e.g. {"pdb_source": "1mbo"}. Only
    # "pdb_source" is required; optional "location" (as `targets` above,
    # default "cytosol") and "ratio" (relative abundance weight among OTHER
    # filler species sharing the same location, default 1.0 -- equal
    # attempt-weight across species if left at the default for all of
    # them). Placed SECOND within its location, around any already-placed
    # targets there, budgeted by filler_occupancy_fraction. Exported to picks
    # by default, into a separate "-filler"-suffixed file when the same
    # (species, location) is also a target (see write_picks and
    # TomogramSpecimenGenerator.export_picks). In TOML, provide as [[filler]]
    # tables.
    filler: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Filler protein species to pack (TOML-only, [[filler]] "
            "tables), each {'pdb_source': <code or path>, 'location': "
            "'cytosol'|'lumen' (optional, default 'cytosol'), 'ratio': 1.0 "
            "(optional, relative attempt-weight among other filler species sharing "
            "the same location)}. Placed SECOND within its location, around any "
            "already-placed targets there. Exported to picks by default, in a "
            "separate '-filler'-suffixed file when the same species and location "
            "is also a target (see write_picks)."
        ),
    )
    # Additive to filler above: pull extra filler species from the
    # bundled reference tables (specter.specimen.
    # PEI2016_CROWDING_TABLE and/or specter.specimen.
    # CRYOETSIM_PARTICLE_TABLE), rather than hand-listing every species.
    # Both can be enabled at once -- their results are concatenated. Always
    # placed at location="cytosol" (these tables have no lumen/cytosol
    # distinction of their own).
    filler_from_pei2016: bool = setting(
        False,
        help=(
            "Additive to filler: also pull filler species "
            "(location='cytosol') from the bundled PEI2016_CROWDING_TABLE (Pei et "
            "al. 2016 generic cytosolic crowding reference)."
        ),
    )
    # Off by default: every table species is then drawn with ratio 1, which
    # is what shipped before the option existed and keeps seeded output
    # unchanged. See build_filler_pool_specs for the normalisation.
    filler_pei2016_abundance_weighting: bool = setting(
        False,
        help=(
            "Only used with filler_from_pei2016: weight each PEI2016 species' "
            "ratio by the paper's relative abundance (occurrence_freq), "
            "normalised to a mean of 1 so the table keeps its share against "
            "other filler. False = equal ratios."
        ),
    )
    filler_from_cryoetsim: bool = setting(
        False,
        help=(
            "Additive to filler: also pull filler species "
            "(location='cytosol') from the bundled CRYOETSIM_PARTICLE_TABLE "
            "(CryoETSim dataset reference, Stojanovska et al. 2025)."
        ),
    )
    # Only affects filler_from_cryoetsim (CRYOETSIM_PARTICLE_TABLE has a
    # "category" column; PEI2016_CROWDING_TABLE doesn't, so this filter
    # has no effect there). None = all 4 usable categories (macromolecules,
    # distractors, transcription_translation, nucleosomes).
    filler_table_categories: list[str] | None = setting(
        None,
        help=(
            "Only used with filler_from_cryoetsim: "
            "restrict to these CRYOETSIM_PARTICLE_TABLE categories (macromolecules, "
            "distractors, transcription_translation, nucleosomes). None = all."
        ),
    )
    # Mass range applied to whichever table(s) above are enabled.
    filler_table_max_mw_kda: float | None = setting(
        None,
        help=(
            "Only used with filler_from_pei2016/"
            "filler_from_cryoetsim: exclude species above this mass, kDa."
        ),
        check="non_negative",
    )
    filler_table_min_mw_kda: float | None = setting(
        None,
        help=(
            "Only used with filler_from_pei2016/"
            "filler_from_cryoetsim: exclude species below this mass, kDa."
        ),
        check="non_negative",
    )
    filler_table_exclude: str | list[str] | None = setting(
        None,
        help=(
            "Only used with filler_from_pei2016/filler_from_cryoetsim: PDB codes to "
            "leave out of the table(s), separated by commas (a list in a TOML "
            "config). Leave out every species that is also a target under another "
            "code: the CryoETSim table holds 15 ribosomes and ribosomal subunits, "
            "which beside a ribosome target are unlabelled copies of it."
        ),
    )
    target_shape: list[int] = setting(
        factory=lambda: [300, 1200, 1200],
        help="Output specimen volume shape in voxels (Z, Y, X).",
    )  # (Z, Y, X) voxels
    voxel_size: float = setting(
        5.0, help="Voxel size in Angstrom.", check="positive"
    )  # Å/voxel
    # Target packing density for `ratio`-mode filler species, as a footprint
    # fraction of EACH REGION's own volume it's placed in (the whole
    # box when `membrane` is empty, since then "cytosol" IS the whole box --
    # see TomogramSpecimenGenerator's own occupancy_fraction docstring).
    # Deliberately high by default -- the packer stops when nothing
    # more fits rather than erroring, so filler simply packs until it
    # jams rather than needing this hand-tuned. Lower it for a deliberately
    # sparser filler layer, or if a small region (e.g. a tight vesicle
    # lumen) makes the candidate pool this implies impractically large.
    filler_occupancy_fraction: float = setting(
        0.5,
        help=(
            "Target packing density for filler "
            "species, as the fraction of the volume of each region it is placed in "
            "that its molecules fill. When [[membrane]] is empty, 'cytosol' is the whole "
            "box. The default is deliberately high: the packer stops when no "
            "further molecule fits, near 0.4, so filler "
            "packs until it jams rather than needing this hand-tuned. Lower "
            "it for a sparser filler layer, or if a small region (e.g. a tight "
            "vesicle lumen) makes the implied candidate pool impractically large."
        ),
        range=(0.0, 1.0),
    )
    packing_gap: float = setting(
        0.0,
        help=(
            "Clearance kept around every target and filler protein, Angstrom, "
            "from its neighbours and from membranes, filaments and beads. 0 lets "
            "them touch and packs densest; larger values pack less densely, with "
            "the proteins evenly spaced. Acts in steps of voxel_size, and below "
            "one voxel it has no effect."
        ),
        check="non_negative",
    )
    # None = auto (coarsen only when the packing grid gets too large).
    packing_voxel_size: float | None = setting(
        None,
        help=(
            "Run protein collision on a "
            "coarser grid than the render, an integer multiple of voxel_size. "
            "Unset = automatic, which only coarsens once the packing grid would be "
            "too large to hold; ordinary boxes are unaffected."
        ),
    )
    # (z, y, x), matching target_shape's axis order. True on an axis lets a
    # placed instance's center stay in-bounds while its body pokes past
    # that wall (truncated naturally at render time) instead of being
    # rejected outright -- e.g. for a tomogram whose xy field of view is a
    # crop of a larger cellular region.
    clip_axes: list[bool] = setting(
        factory=lambda: [False, False, False],
        help=(
            "(z, y, x) -- True on an axis lets a placed instance's "
            "body extend past that wall (truncated at render time) instead of "
            "being rejected outright. TOML-only (list[bool])."
        ),
    )
    # Unset (default): the volume is exactly target_shape, and a tilt series
    # of it mirrors its edges to fill what a tilted beam sees beyond them.
    # Set: target_shape stays the field of view, and the volume is built
    # wider around it (pipelines._tomogram.tilt_canvas_shape), so every tilt
    # up to this angle images real specimen rather than a reflection.
    max_tilt_angle: float | None = setting(
        None,
        help=(
            "Largest tilt, in degrees, a tilt series of this tomogram will "
            "reach. Unset = the volume is exactly target_shape, and a tilted "
            "view mirrors its edges to fill what lies beyond them. Set = "
            "target_shape is the field of view and the volume is built wider "
            "across tilt_axis to hold everything a view at this tilt passes "
            "through, with each n_copies scaled by the added area; picks and "
            "label volumes cover the whole volume. A 300 x 1200 x 1200 field "
            "at 60 degrees becomes 300 x 1280 x 2936 about y."
        ),
        range=(0.0, 89.0),
    )
    tilt_axis: TiltAxis = setting(
        "y",
        help=(
            "Only used with max_tilt_angle: the axis the tilt series will "
            "tilt about, the same as its own tilt_axis. The volume is "
            "widened along the other axis."
        ),
    )
    # Relative to the current working directory, like any other CLI path
    # argument -- see default_pdb_cache_dir for the unset case.
    pdb_cache_dir: str = pdb_cache_dir_setting()
    seed: int | None = seed_setting(
        "specimen assembly: placement, orientations and membrane shapes",
        "Each of --n_tomograms gets its own seed derived from this one. Unset "
        "draws one and prints it, so every run differs and any run can be "
        "repeated.",
    )

    # --- Membranes (optional) ---
    # [[membrane]] tables, one organelle TEMPLATE each, composited into the
    # shared tomogram (specter.specimen.tomogram.MembraneInstance). Empty
    # (default): no membrane, and the whole tomogram is one cytosol region.
    # A table names a `kind` ("vesicle", "tubules", "cisterna",
    # "mitochondrion") and any of that kind's settings, each a scalar or a
    # [low, high] range drawn per instance, e.g. {"kind": "vesicle",
    # "radius": [200.0, 300.0], "n_copies": 3}. The keys are passed to
    # specter.specimen.membrane.MembraneGenerator, except two:
    #   - "n_copies" (int, default 1): that many independent instances of
    #     the template, each seeded from (config.seed, entry, copy), so
    #     that editing an entry never changes another one's instances.
    #     Positions come from collision-rejecting random
    #     placement; an instance that does not fit is dropped.
    #   - "target_shape" = [Z, Y, X] voxels. Default omitted: sized to the
    #     organelle that was drawn.
    # voxel_size, seed, device and pdb_cache_dir come from this config.
    membrane: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Membrane-bound organelles (TOML only, one [[membrane]] table per "
            "template); empty by default, which leaves the whole tomogram one "
            "cytosol region. Each table names a kind ('vesicle', 'tubules', "
            "'cisterna' or 'mitochondrion') and any of that kind's settings, "
            "each a scalar or a [low, high] range in Angstrom: vesicle "
            "radius/elongation/undulation/layers; tubules radius/length/"
            "branches; cisterna diameter/lumen_width/fenestrations/inclination "
            "(degrees from the xy plane); "
            "mitochondrion radius/length/crista_spacing/membrane_gap. "
            "'n_copies' (default 1) places that many independently drawn "
            "instances; a size left unset is held to what the box can hold."
        ),
    )
    # Each {"pdb_source": <code or path>, "n_copies": 1, "parameterization":
    # "shtyrov"}. In TOML, provide as [[membrane_transmembrane_specs]] tables.
    # "n_copies" is per membrane instance, and is a request rather than a
    # guarantee -- MembraneGenerator.place_transmembrane warns and places
    # fewer if the surface can't fit that many at
    # membrane_min_transmembrane_spacing.
    # Applies across ALL membrane instances (not per-instance in v1). Only
    # meaningful when `membrane` is set (no bilayer to embed into otherwise).
    membrane_transmembrane_specs: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Transmembrane protein species (TOML-"
            "only, [[membrane_transmembrane_specs]] tables), each {'pdb_source': "
            "<code or path>, 'n_copies': 1, 'parameterization': 'shtyrov'}. Only "
            "meaningful when [[membrane]] is set, applies across all instances."
        ),
    )
    membrane_region_density_threshold: float | None = setting(
        None,
        help=(
            "Passed through to "
            "TomogramSpecimenGenerator's own region_density_threshold."
        ),
        range=(0.0, 1.0),
    )
    membrane_region_max_passes: int = setting(
        300,
        help="Passed through to TomogramSpecimenGenerator's own region_max_passes.",
        check="positive",
    )
    membrane_min_transmembrane_spacing: float = setting(
        40.0,
        help=(
            "Minimum center-to-center "
            "spacing between placed transmembrane proteins, Angstrom. Only "
            "meaningful when [[membrane]] is set."
        ),
        check="non_negative",
    )
    # The parameterization for EVERYTHING this command renders from atoms:
    # targets, filler, filaments, microtubules, the carbon film, the bilayer
    # and its transmembrane proteins. Everything placed lands in one summed
    # volume, so modelling parts of it with different scattering factors is a
    # choice to make deliberately -- a [[membrane]] table naming its own
    # "parameterization" still overrides this for that population (see
    # run_build_tomogram), but nothing does so by default. The single
    # exception is gold fiducials: Shtyrov fits per bonded species and has no
    # elemental gold, so beads fall back to Peng, the same per-element
    # fallback PotentialBuilder uses (see TomogramSpecimenGenerator._stamp_beads). Spelled the same as
    # ParticleStackConfig.scattering_factors -- one config vocabulary across
    # commands, distinct from the internal `parameterization=` kwarg it feeds.
    scattering_factors: ScatteringFactors = setting(
        "shtyrov",
        help=(
            "Atomic scattering-factor parameterization for "
            "everything rendered from atoms: targets, filler, filaments, "
            "microtubules, bilayer and transmembrane proteins. A "
            "[[membrane]] table naming its own 'parameterization' overrides this for "
            "that population. The carbon film and gold beads take "
            "bulk_scattering_factors instead."
        ),
    )
    # Everything specter renders that is NOT a biomolecule: the carbon film and gold beads.
    # Kept separate from `scattering_factors` on purpose -- Shtyrov fits bonded
    # species of biomolecules over 0.011-0.62 1/A, so bulk materials are out of
    # its domain and a mean inner potential (a k=0 quantity) extrapolates below
    # the fitted range. Kirkland/Lobato/Peng are per-element, valid at k=0, and
    # agree there. See ice._kernels.build_water_kernel for the measurements.
    bulk_scattering_factors: ScatteringFactors = setting(
        "kirkland",
        help=(
            "Atomic scattering-factor parameterization for the carbon film and gold beads, that is, everything rendered that is not a biomolecule. Deliberately separate from scattering_factors: Shtyrov is fitted for biomolecules, and these materials are outside that domain."
        ),
    )
    # Forwarded to every PDB built for this tomogram. Only takes effect for
    # scattering_factors="shtyrov" (the only one that types atoms) and
    # only when a Monomer Library is available via $CLIBD_MON.
    readd_hydrogens: bool | Literal["auto"] = setting(
        "auto",
        help=(
            "Whether to replace a structure's own hydrogens with "
            "the monomer library's ideal geometry: 'auto' (default) keeps hydrogens "
            "the file already carries and adds them only when it has none, true "
            "always re-adds, false never adds hydrogen density (they still inform "
            "atom typing). Needs a Monomer Library on $CLIBD_MON to have any effect."
        ),
    )
    # Unset falls back to $CLIBD_MON. A field as well as a variable because
    # the library changes the rendered potential, so a run should be
    # reproducible from its own config -- see ParticleStackConfig's own note.
    monomer_library_path: str | None = monomer_library_path_setting()
    # Off by default: a deposited B-factor is refinement output, not a
    # measured mean-square displacement, and applying a structure's own
    # column silently makes the rendered specimen depend on who deposited
    # it. Requires scattering_factors="shtyrov"; anything else raises.
    use_deposited_bfactors: bool = setting(
        False,
        help=(
            "Damp each atom by the B-factor its structure "
            "deposits, instead of rendering the model statically. Only a PER-ATOM "
            "B adds anything an envelope cannot: a uniform one is the same "
            "exp(-B k^2/4) as --bfactor, so setting both double-counts. A deposited "
            "column is refinement output rather than a measured displacement, and "
            "cryo-EM entries often carry a constant or zero one. Requires "
            "scattering_factors='shtyrov'."
        ),
    )

    # --- Filaments (optional, additive on top of membranes if present) ---
    # One dict per filament species, mapping straight onto
    # specter.specimen.filament.FilamentSpec's own kwargs, e.g.
    # {"code": "3JAL", "frame": "microtubule_dimer", "step": 82.0,
    # "flex_deg": 3.0, "n_copies": 4} (PROTOFILAMENT_SPEC's free
    # protofilament: one tubulin dimer of the 3JAL microtubule).
    # Placed via specter.specimen.filament.place_filaments -- specter-native
    # random-walk placement, with no region-gating and no collision
    # avoidance against the membrane shell or each other, but DOES get
    # avoided by targets/filler packing (placed right after membranes,
    # before protein fill -- see TomogramSpecimenGenerator's own
    # docstring). In TOML, provide as [[filaments]] tables.
    filaments: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Filament species to scatter through the tomogram (TOML-"
            "only, [[filaments]] tables), each mapping onto "
            "specter.specimen.filament.FilamentSpec kwargs, e.g. {'code': '3JAL', "
            "'frame': 'microtubule_dimer', 'step': 82.0, 'flex_deg': 3.0, "
            "'n_copies': 4}. Placed right after "
            "membranes, before targets/filler -- no region-gating, no collision "
            "avoidance against the membrane shell or each other, but targets/"
            "filler DO avoid already-placed filaments."
        ),
    )
    # Convenience toggle: also place the bundled ACTIN_SPEC preset (real
    # F-actin helical repeat -- 27.5 A step and a -166.6 deg twist, measured) without
    # hand-writing a [[filaments]] entry. Additive to filaments above (both
    # may be set at once). ACTIN_SPEC's own n_copies default (1) applies
    # here too -- for more instances or other single-strand species, use
    # [[filaments]] instead. Microtubules are NOT a filament species: they
    # are whole tubes, see [[microtubules]] below.
    actin: bool = setting(
        False,
        help=(
            "Convenience toggle: also place the bundled ACTIN_SPEC preset "
            "(real F-actin helical repeat) without writing a [[filaments]] entry. "
            "Additive to filaments above. For more instances or other single-strand "
            "species, use [[filaments]]; for microtubules use [[microtubules]]."
        ),
    )

    # --- Microtubules (optional, additive on top of filaments/membranes) ---
    # One dict per microtubule species, mapping straight onto
    # specter.specimen.filament.MicrotubuleSpec's own kwargs, e.g.
    # {"n_copies": 2, "n_protofilaments": 13, "bend_radius": 3e4}. Real
    # 13-protofilament tubes (lumen, A-lattice seam, tubulin dimer wall),
    # not the single protofilament PROTOFILAMENT_SPEC gives. Placed in the
    # same phase as filaments -- no region-gating, no collision avoidance,
    # but avoided by targets/filler afterwards. `code` defaults to a dimer
    # extracted from a deposited microtubule reconstruction (fetched and
    # cached on first use); `length` defaults to the volume diagonal so a
    # microtubule crosses the field. In TOML, provide as [[microtubules]]
    # tables.
    microtubules: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Microtubule species to scatter through the tomogram "
            "(TOML-only, [[microtubules]] tables), each mapping onto "
            "specter.specimen.filament.MicrotubuleSpec kwargs, e.g. {'n_copies': 2, "
            "'n_protofilaments': 13, 'bend_radius': 30000.0}. Real 13-protofilament "
            "tubes with a lumen and an A-lattice seam -- not the single protofilament "
            "[[filaments]] with a tubulin dimer would give. Placed alongside "
            "filaments: no region-gating, no collision avoidance, but targets/filler "
            "DO avoid them."
        ),
    )

    # --- Carbon support film (optional, single film) ---
    # Zero or one [[carbon_film]] table, mapping onto
    # specter.specimen.CarbonFilmSpec's own kwargs (thickness, hole_radius,
    # edge_fraction, edge_side, edge_roughness) -- e.g.
    # {"hole_radius": 6000.0, "edge_fraction": [0.02, 0.05]}. Painted
    # directly into the volume before anything else is placed; placement
    # (membranes/targets/filler) is NOT carbon-aware (a documented,
    # CTS-parity limitation -- see TomogramSpecimenGenerator's own
    # docstring). More than one entry raises. Empty (default): no carbon
    # film, pure ice.
    carbon_film: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Zero or one [[carbon_film]] table (TOML-only) describing a carbon "
            "support film, mapping onto specter.specimen.CarbonFilmSpec kwargs "
            "(thickness, hole_radius, edge_fraction, edge_side, edge_roughness). "
            "Painted into the volume before anything else is "
            "placed; not carbon-aware for placement (see TomogramSpecimenGenerator's "
            "own docstring). Empty (default): no carbon film."
        ),
    )

    # --- Gold fiducial beads (optional) ---
    # One dict per bead population, {"radius": <Angstrom or [low, high]>,
    # "n_copies": 1}. "radius" is required; a [low, high] pair draws a
    # fresh radius per instance, giving the population size dispersity
    # real colloidal gold has (see specter.specimen.TomogramBeadSpec).
    # Placed via the same RSA packing used for membranes/targets/filler,
    # avoiding the membrane shell and any already-placed filaments -- NOT
    # region-gated to cytosol/lumen (see TomogramBeadSpec's own
    # docstring). In TOML, provide as [[beads]] tables.
    beads: list[dict[str, Any]] = setting(
        factory=list,
        help=(
            "Gold fiducial bead populations to pack (TOML-only, [[beads]] "
            "tables), each {'radius': <Angstrom or [low, high]>, 'n_copies': 1}. "
            "A [low, high] radius draws a fresh size per bead, giving the population "
            "the dispersity real colloidal gold has. Placed via the same "
            "RSA packing as membranes/targets/filler, avoiding the membrane shell "
            "and already-placed filaments -- not region-gated to cytosol/lumen."
        ),
    )

    # How irregular each fiducial's boundary is, as an RMS fraction of its
    # radius -- see specter.specimen._grid's BeadGenerator. Either one
    # number or a [low, high] pair drawn per bead. 0.0 gives clean
    # spheres.
    bead_roughness: ScalarOrRange = setting(
        0.12,
        help=(
            "How irregular each gold fiducial's boundary is, as an "
            "RMS fraction of its radius. One number, or a [low, high] pair drawn per "
            "bead so a population mixes near-round and misshapen particles. 0.0 gives "
            "clean spheres; 0.12-0.20 reads as an irregular particle."
        ),
        check="non_negative_ordered",
    )

    # --- Ground-truth picks & segmentation ---
    write_picks: bool = setting(
        True,
        help=(
            "Write one copick-style .ndjson pick file per species "
            "alongside the volume. Filler species (declared via 'ratio', not "
            "'n_copies') are included by default; TomogramProteinSpec's "
            "role/export_picks docstrings describe how to exclude them."
        ),
    )
    annotation_version: str = setting(
        "1.0",
        help=(
            "Version string used in pick filenames "
            "('{species}-{version}_orientedpoint.ndjson')."
        ),
    )
    # Save per-instance integer label volumes as .mrc alongside the density
    # volume ({filename}_protein_labels.mrc always; membrane mode also gets
    # {filename}_membrane_labels.mrc and {filename}_regions.mrc (0=cytosol/
    # 1=shell/2=lumen/3=carbon film)) -- cast to uint16 (MRC has no int32 mode). The
    # segmentation mask, not a coordinate file, is the intended ground truth
    # for membrane geometry (a membrane surface has no single natural
    # "position" the way a protein does).
    write_segmentation: bool = setting(
        True,
        help=(
            "Save per-instance integer label volumes as "
            ".mrc alongside the density volume. They are the intended ground "
            "truth for membrane geometry specifically (not a coordinate file, since a "
            "membrane surface has no single natural 'position' the way a protein "
            "does). {filename}_protein_labels.mrc is always written; "
            "{filename}_membrane_labels.mrc and {filename}_regions.mrc "
            "(0=cytosol/1=shell/2=lumen/3=carbon film) are added when "
            "[[membrane]] is set."
        ),
    )

    # --- Compute ---
    # "cpu" | "cuda" | "cuda:0" | a bare GPU index ("0") | a comma-separated
    # list of GPU indices ("0,1,2") to pool multiple GPUs for concurrent
    # per-species rendering (see render_workers below). A pooled value's
    # first entry becomes the primary device for everything else (see
    # specter.devices.DeviceSpec.primary_and_pool).
    device: str = setting(
        "cuda",
        help=(
            "cpu | cuda | cuda:0 | 0,1,2. Drives the whole "
            "MembraneGenerator/TomogramSpecimenGenerator pipeline (shape field, "
            "bilayer profile, rasterization, transmembrane/targets/filler "
            "PotentialBuilder rendering). Packing itself always runs on the CPU "
            "regardless (vesin's neighbor list is both slower and OOM-prone on "
            "GPU at realistic particle counts). A comma-separated list of GPU "
            "indices pools those GPUs for concurrent per-species rendering "
            "(see render_workers); the first entry becomes the primary device "
            "for everything else. There is no 'auto': name every GPU to use."
        ),
    )  # falls back to CPU when none is available
    # Device for the shared canvas tensors (volume/instance_labels/
    # membrane_labels), decoupled from `device` above (which stays the
    # compute device for rendering/rotation/field-generation regardless).
    # None (default): same as `device` -- one device for everything, the
    # original behaviour. "auto": estimate the canvas' own memory
    # footprint from target_shape/voxel_size and fall back to "cpu" if it
    # would exceed half of `device`'s currently free memory (see
    # TomogramSpecimenGenerator.recommend_accumulator_device's own
    # docstring). Explicit "cpu" always works regardless of that
    # estimate, keeping `device`="cuda" (fast rendering/rotation) while
    # letting the canvas itself be sized by system RAM instead of GPU
    # VRAM -- e.g. a large field of view at fine voxel_size can need tens of
    # GB, past any single GPU's VRAM but often fine in system RAM on a
    # workstation/cluster node. Rotation/rendering speed is unaffected
    # either way; the only added cost is moving each already-small
    # rotated chunk across devices once, not the canvas itself.
    accumulator_device: str | None = setting(
        None,
        help=(
            "Device for the shared canvas tensors "
            "(volume/instance_labels/membrane_labels), decoupled from 'device' "
            "above (which stays the compute device regardless). None (default): "
            "same as 'device'. 'auto': estimate the canvas' own memory footprint "
            "and fall back to 'cpu' if it would exceed half of 'device''s "
            "currently free memory. Explicit 'cpu' always keeps 'device'='cuda' "
            "for fast rendering/rotation while letting the canvas itself be sized "
            "by system RAM instead of GPU VRAM, for a large field of "
            "view at fine voxel_size whose canvas alone would exceed any single "
            "GPU's VRAM. Rotation/rendering speed is unaffected either way; only "
            "each already-small rotated chunk crosses devices, never the canvas "
            "itself."
        ),
    )
    # How many PDB species render/fetch concurrently within a single
    # tomogram: membrane_transmembrane_specs (rendered once, shared across
    # every [[membrane]] entry/n_copies copy, membrane mode only) and
    # targets/filler (cytosol/lumen protein-fill, rendered + PDB-fetched
    # once per tomogram, always) -- see MembraneGenerator/
    # TomogramSpecimenGenerator's own render_workers docstrings. Default 1:
    # fully serial, identical to the original behaviour. "auto" resolves
    # per-pool via specter.specimen._parallel_render.
    # recommend_render_workers -- min(n_species, 8), the measured sweet spot
    # from a full production-scale sweep (see that function's own
    # docstring); recommended over hand-picking a number.
    render_workers: int | Literal["auto"] = setting(
        1,
        help=(
            "Number of PDB species rendered concurrently within "
            "one tomogram (membrane_transmembrane_specs and targets/filler each "
            "get their own concurrent build pass). Default 1 (serial). Raise it "
            "for tomograms with several species, especially "
            "with n_copies>1 [[membrane]] entries (all instances of one entry "
            "share one render pass). Set to 'auto' to pick min(n_species, "
            "8) per pool automatically, the measured sweet spot from a full "
            "production-scale sweep; see "
            "specter.specimen._parallel_render.recommend_render_workers. Round-"
            "robins across device's GPU pool when device is set to a "
            "comma-separated list of GPU indices (see device above); device choice was "
            "measured to barely matter at the recommended worker count."
        ),
    )
    # Instances rotated per GPU batch, per species, in the targets/filler
    # protein-fill stage (TomogramSpecimenGenerator's own chunk_size
    # constructor kwarg -- rotate_volume batches ALL of a species' accepted
    # instances into one call when this is None, the original behaviour).
    # Fine at small scale, but a species with hundreds of instances (a real
    # filler species count at production target_shape/occupancy_fraction) can
    # then need many GB for one rotation call alone -- confirmed directly:
    # an 8.7 GB single allocation from one such batch, on top of whatever
    # else was already resident, was what actually tipped a production-
    # scale run into a CUDA OOM. None (default) preserves the original,
    # small-scale-safe behaviour; set e.g. 32-64 once a config's species
    # counts get into the hundreds. Named render_chunk_size (not bare
    # chunk_size) to keep it distinct from MicrographConfig's own
    # crowd_chunk_size, a different chunking knob entirely.
    render_chunk_size: int | None = setting(
        None,
        help=(
            "Instances rotated per GPU batch, per species, when "
            "rendering targets/filler. None (default) rotates all of a species' "
            "accepted instances in one batched call. That suits a small run, but a "
            "species with hundreds of instances can then need many GB for that "
            "one call. Set e.g. 32-64 once species counts get into the hundreds."
        ),
        check="positive",
    )

    # --- Output ---
    # One path field, not one per layout: this is the single directory a run
    # writes under, read as the leaf when untracked and as the root of the
    # numbered job tree when tracked. `None` rather than a baked-in default
    # because which default applies is not knowable until tracking is -- see
    # pipelines._common.resolve_output_dir.
    output_dir: str | None = output_dir_setting("save output files", "tomograms")
    filename: str = setting(
        "tomogram", help="Base name for the output volume (no extension)."
    )

    # --- Job tracking (opt-in) ---
    # Setting `project` or `job_id` routes output through `specter.jobs`
    # instead of the flat output_dir/filename layout above: the directory
    # becomes output_dir/[project/]tomograms/J00N/, numbered and with a
    # job.json recording the full parameter set, git commit and status.
    # Neither is required -- leaving both unset keeps today's exact flat
    # behavior. When chained via `run_tilt_series(..., tomogram_config=...)`,
    # leaving both unset here *and* tracking the outer TiltSeriesConfig
    # cascades that project into this config automatically, so one tracked
    # chained call produces two separate, same-project jobs (one
    # "tomograms", one "tiltseries"), linked implicitly by the resulting
    # tiltseries job's volume_path pointing into this job's directory.
    project: str | None = project_setting(
        "tomograms",
        "When chained via --tomogram_config on `specter simulate tiltseries`, "
        "leaving this unset while tracking the tiltseries run cascades that "
        "project here automatically.",
    )
    job_id: str | None = job_id_setting()

    #: Every field that can put something in the volume. A tomogram needs
    #: at least one of them, which is a DISJUNCTION and so cannot be
    #: expressed as "this field has no default" -- each one has a default
    #: individually. Kept here as the single source of truth so the
    #: pipeline's guard and the CLI's pre-check cannot drift apart; the
    #: two report the same condition to different audiences.
    SPECIES_SOURCE_FIELDS: ClassVar[tuple[str, ...]] = (
        "targets",
        "filler",
        "filler_from_pei2016",
        "filler_from_cryoetsim",
        "membrane",
        "filaments",
        "actin",
        "microtubules",
        "carbon_film",
        "beads",
    )

    @property
    def has_any_species(self) -> bool:
        """Whether anything at all would be placed in the volume."""
        return any(getattr(self, name) for name in self.SPECIES_SOURCE_FIELDS)


TOMOGRAM_HELP: dict[str, str] = help_of(TomogramConfig)
