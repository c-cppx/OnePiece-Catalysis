from __future__ import annotations

from dataclasses import dataclass

from onepiece.nodes.specs import SemanticFieldSpec, TableContractSpec


@dataclass(frozen=True, slots=True)
class RecipeCatalogEntry:
    """Design-time recipe declaration shown by Studio before execution."""

    kind: str
    label: str
    stage: str
    inputs: tuple[TableContractSpec, ...]
    user_parameters: tuple[str, ...]
    outputs: tuple[str, ...]
    backend_functions: tuple[str, ...] = ()


def _field(
    name: str,
    label: str,
    value_type: str,
    *,
    unit: str | None = None,
    required: bool = True,
    grain: str = "per_row",
    description: str = "",
    allowed_sources: tuple[str, ...] = ("column",),
) -> SemanticFieldSpec:
    return SemanticFieldSpec(
        name=name,
        label=label,
        value_type=value_type,
        required=required,
        unit=unit,
        grain=grain,
        description=description,
        allowed_sources=allowed_sources,
    )


def recipe_catalog() -> tuple[RecipeCatalogEntry, ...]:
    """Return the planned scientific recipe catalogue.

    ``stage='prototype'`` entries are the deliberately small first executable
    set. Other entries exist so their semantic contracts can guide ingestion
    and UI design without pretending they are implemented node handlers.
    """

    def table(
        label: str, *fields: SemanticFieldSpec, port: str = "table"
    ) -> TableContractSpec:
        return TableContractSpec(port, label, tuple(fields))

    energy = _field("energy", "Calculated energy", "number", unit="eV")
    structure = _field(
        "structure",
        "ASE Atoms object",
        "ase.Atoms",
        allowed_sources=("column", "ase_from_calculation"),
    )
    reservoirs = table(
        "Declared reservoirs",
        _field("species", "Reservoir species", "string"),
        _field("energy", "Reservoir energy", "number", unit="eV"),
        _field("energy_basis", "Energy basis", "string"),
        port="reservoirs",
    )
    return (
        RecipeCatalogEntry(
            "energy.linear_combination",
            "Energy expression",
            "prototype",
            (table("States", energy),),
            ("terms and coefficients", "output unit", "normalization"),
            ("energy_result",),
            ("onepiece.workflows.engine.apply_operation",),
        ),
        RecipeCatalogEntry(
            "energy.formation",
            "Formation or mixing energy",
            "prototype",
            (table("Products", energy, structure),),
            ("element reservoirs", "stoichiometric basis", "normalization"),
            ("formation_energy",),
        ),
        RecipeCatalogEntry(
            "energy.alloy_formation",
            "Alloy formation energy",
            "prototype",
            (table("Alloys", energy, structure, port="calculations"), reservoirs),
            ("species-to-count-column map", "modifier species", "normalization", "energy basis"),
            ("alloy_formation_energy",),
            ("onepiece.convergence.build_alloying_energy_convergence",),
        ),
        RecipeCatalogEntry(
            "energy.adsorption",
            "Adsorption energy",
            "prototype",
            (
                table(
                    "Adsorbed states",
                    energy,
                    structure,
                    _field(
                        "surface_reference_energy",
                        "Clean-surface energy",
                        "number",
                        unit="eV",
                        allowed_sources=("column", "reference_table"),
                    ),
                    _field(
                        "adsorbate_stoichiometry",
                        "Adsorbate composition/count",
                        "composition",
                        allowed_sources=("column", "ase_derived", "constant"),
                    ),
                    port="calculations",
                ),
                reservoirs,
            ),
            ("species-to-count-column/constant map", "energy basis", "missing-reservoir policy"),
            ("adsorption_energy",),
            ("onepiece.adsorption.add_elemental_adsorption_energy",),
        ),
        RecipeCatalogEntry(
            "descriptor.ase_structure",
            "ASE structure descriptors",
            "prototype",
            (table("Calculations", structure),),
            ("layer axis", "geometric tolerances", "host/modifier when needed"),
            ("formula", "element_counts", "geometry_descriptors", "quality_flags"),
            ("onepiece.ase_analysis.add_ase_analysis_descriptors",),
        ),
        RecipeCatalogEntry(
            "descriptor.atomic_charge",
            "Atomic charge descriptors",
            "prototype",
            (
                table(
                    "Calculations",
                    structure,
                    _field(
                        "charge_data",
                        "ACF or CHGCAR data",
                        "path_or_array",
                        allowed_sources=("column", "file_relative_to_calculation"),
                    ),
                    _field(
                        "valence_reference",
                        "Valence-electron reference",
                        "array",
                        required=False,
                        allowed_sources=("column", "POTCAR", "OUTCAR"),
                    ),
                ),
            ),
            ("charge method", "coordinate tolerance", "missing-file policy"),
            ("atomic_charges", "charge_quality", "charge_totals"),
            ("onepiece.vasp.add_atomic_charge_descriptors",),
        ),
        RecipeCatalogEntry(
            "energy.reaction",
            "Reaction energy",
            "prototype",
            (table("States", energy),),
            ("state-energy coefficients", "energy basis", "reference scheme"),
            ("reaction_energy",),
        ),
        RecipeCatalogEntry(
            "thermo.gibbs",
            "Gibbs/free-energy correction",
            "prototype",
            (table("States", energy, structure),),
            ("gas or adsorbate model", "temperature or symbolic T", "energy column"),
            ("free_energy", "G_gas_T", "G_adsorbate_T"),
            ("onepiece.thermo.add_gibbs_free_energy",),
        ),
        RecipeCatalogEntry(
            "energy.surface_alloy",
            "Surface-alloy formation energy",
            "prototype",
            (table("Surface alloys", energy, structure, port="calculations"), reservoirs),
            (
                "reference calculation name",
                "Cu/Ni/Zn/Ga atom-count columns",
                "elemental reservoirs",
            ),
            ("surface_alloy_formation_energy",),
        ),
        RecipeCatalogEntry(
            "phase.surface",
            "Surface phase diagram",
            "later",
            (table("Candidate phases", energy, structure),),
            ("reservoirs", "surface area", "scan variables and ranges", "candidate rules"),
            ("phase_expressions", "stable_regions"),
            ("onepiece.phase_diagrams.build_surface_phase_diagram",),
        ),
        RecipeCatalogEntry(
            "descriptor.charge_transfer",
            "Charge transfer versus reference",
            "later",
            (table("Target states", structure),),
            ("charge columns", "reference matching", "atom mapping", "adsorbate atom definition"),
            ("charge_deltas", "charge_balance"),
            ("onepiece.vasp.add_adsorbate_charge_descriptors",),
        ),
        RecipeCatalogEntry(
            "descriptor.magnetism",
            "Atomic magnetic moments",
            "later",
            (table("Calculations", structure),),
            ("moment source", "atom grouping"),
            ("atomic_magnetic_moments",),
            ("onepiece.vasp.add_atomic_magnetic_moment_descriptors",),
        ),
        RecipeCatalogEntry(
            "descriptor.electronic",
            "DOS/PDOS descriptors",
            "later",
            (table("Calculations", structure),),
            ("DOS source", "atoms/elements", "orbitals", "energy window", "spin"),
            ("integrated_dos", "band_center", "band_filling"),
            ("onepiece.vasp.add_projected_dos_descriptors",),
        ),
        RecipeCatalogEntry(
            "analysis.convergence",
            "Convergence analysis",
            "later",
            (table("Convergence calculations", energy),),
            ("series key", "tested parameter", "reference state", "thresholds"),
            ("convergence_detail", "convergence_summary"),
            ("onepiece.convergence.summarize_total_energy_convergence",),
        ),
        RecipeCatalogEntry(
            "analysis.reaction_path",
            "Reaction path and barrier",
            "later",
            (table("Path images", energy, structure),),
            ("path grouping", "image order", "endpoint/reference convention"),
            ("reaction_profile", "barriers"),
            ("onepiece.adsorption.copt.copt_barrier_summary",),
        ),
        RecipeCatalogEntry(
            "spectroscopy.ir",
            "IR-frequency matching",
            "later",
            (
                table(
                    "Vibrational states",
                    _field("frequencies", "Frequencies", "array", unit="cm^-1"),
                ),
            ),
            ("species", "reference peaks", "tolerance", "scaling"),
            ("ir_matches",),
            ("onepiece.ir.add_ir_peak_matches",),
        ),
    )
