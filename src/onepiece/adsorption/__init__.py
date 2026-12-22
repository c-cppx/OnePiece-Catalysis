"""Adsorption analysis: formula parsing, reference assignment, and energy math.

The implementation lives in focused submodules; every public name remains
importable from ``onepiece.adsorption`` for backward compatibility.

- :mod:`onepiece.adsorption.formulas` -- formula/structure stoichiometry and
  adsorbate name detection
- :mod:`onepiece.adsorption.references` -- gas/surface reference assignment
  and OnePiece HDF source reading
- :mod:`onepiece.adsorption.energies` -- adsorption-energy math
- :mod:`onepiece.adsorption.copt` -- constrained-optimization path analysis
"""

from onepiece.adsorption.copt import (
    annotate_copt_paths,
    copt_barrier_summary,
    copt_profile_points,
    is_constrained_optimization,
)
from onepiece.adsorption.energies import (
    add_adsorption_energies,
    add_catalysis_hub_adsorption_energies,
    add_elemental_adsorption_energy,
    add_elemental_adsorption_free_energy,
    add_recipe_adsorption_energies,
    adsorption_view,
    calculate_adsorption_energy,
    normalize_adsorption_energy_per_adsorbate,
)
from onepiece.adsorption.formulas import (
    ADSORBATE_PATTERN,
    DEFAULT_ADSORBATE_TOKENS,
    DEFAULT_NAME_DELIMITERS,
    DEFAULT_REFERENCE_DESCENDANT_MARKERS,
    FORMULA_PATTERN,
    NAME_COPT_PATTERN,
    add_element_count_columns,
    adsorbate_counts_from_structures,
    atom_counts,
    compile_adsorbate_pattern,
    compile_reference_descendant_pattern,
    count_element,
    count_element_in_structure,
    formula_counts,
    get_all_elements,
    guess_adsorbate,
    primary_structure,
    row_element_count_map,
    row_elements,
    structure_columns_in_frame,
    surface_key_from_name,
)
from onepiece.adsorption.references import (
    DEFAULT_FORMULA_GAS_SPECIES,
    EQUATION_TOKEN_PATTERN,
    NON_METAL_REFERENCE_ELEMENTS,
    GasReferences,
    annotate_adsorbates,
    assign_references_before_merge,
    assign_surface_reference_descendants,
    assign_surface_references,
    choose_surface_references,
    default_room_temperature_phase,
    infer_adsorbate_recipe,
    infer_adsorption_recipes,
    infer_reference_equation_from_formula,
    parse_reference_equation,
    read_onepiece_hdf,
    read_onepiece_hdfs,
)
from onepiece.adsorption.sites import (
    DEFAULT_ADSORBATE_ELEMENTS,
    add_adsorption_site_average_bader_charge,
    add_adsorption_site_columns,
    adsorption_site_from_structure,
)
from onepiece.adsorption.visualization import (
    adsorption_bonds,
    adsorption_neighbourhood_indices,
    plot_adsorption_views,
    prepare_adsorption_render_atoms,
    save_adsorption_views,
)

__all__ = [
    "adsorption_bonds",
    "adsorption_neighbourhood_indices",
    "ADSORBATE_PATTERN",
    "DEFAULT_ADSORBATE_TOKENS",
    "DEFAULT_ADSORBATE_ELEMENTS",
    "DEFAULT_FORMULA_GAS_SPECIES",
    "DEFAULT_NAME_DELIMITERS",
    "DEFAULT_REFERENCE_DESCENDANT_MARKERS",
    "EQUATION_TOKEN_PATTERN",
    "FORMULA_PATTERN",
    "GasReferences",
    "NAME_COPT_PATTERN",
    "NON_METAL_REFERENCE_ELEMENTS",
    "add_adsorption_energies",
    "add_adsorption_site_columns",
    "add_adsorption_site_average_bader_charge",
    "add_catalysis_hub_adsorption_energies",
    "add_element_count_columns",
    "add_elemental_adsorption_energy",
    "add_elemental_adsorption_free_energy",
    "add_recipe_adsorption_energies",
    "adsorbate_counts_from_structures",
    "adsorption_view",
    "calculate_adsorption_energy",
    "normalize_adsorption_energy_per_adsorbate",
    "adsorption_site_from_structure",
    "plot_adsorption_views",
    "prepare_adsorption_render_atoms",
    "annotate_adsorbates",
    "annotate_copt_paths",
    "assign_references_before_merge",
    "assign_surface_references",
    "assign_surface_reference_descendants",
    "atom_counts",
    "choose_surface_references",
    "compile_adsorbate_pattern",
    "compile_reference_descendant_pattern",
    "copt_barrier_summary",
    "copt_profile_points",
    "count_element",
    "count_element_in_structure",
    "default_room_temperature_phase",
    "formula_counts",
    "get_all_elements",
    "guess_adsorbate",
    "infer_adsorbate_recipe",
    "infer_adsorption_recipes",
    "infer_reference_equation_from_formula",
    "is_constrained_optimization",
    "parse_reference_equation",
    "primary_structure",
    "read_onepiece_hdf",
    "read_onepiece_hdfs",
    "row_element_count_map",
    "row_elements",
    "save_adsorption_views",
    "structure_columns_in_frame",
    "surface_key_from_name",
]
