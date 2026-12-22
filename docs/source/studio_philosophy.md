# How To Think About OnePiece Studio

OnePiece Studio is meant to help you turn a scientific DataFrame into a visible,
reproducible chain of decisions. It is not primarily a drawing program, and it
is not a spreadsheet in which cells are edited until a plot looks right.

The central question is:

> Which DataFrame, produced by which explicit operations, is this scientific
> conclusion based on?

Studio keeps the answer visible as a workflow of nodes and edges.

## The basic mental model

There are three things to understand:

- A **node** is one complete DataFrame state.
- An **edge** is one operation that creates a new DataFrame from one or more
  existing DataFrames.
- A **view** displays a prepared DataFrame as a table or graph without changing
  its scientific contents.

```text
source DataFrame
      │
      │ filter rows
      ▼
valid calculations
      │
      │ calculate adsorption energy
      ▼
adsorption-energy DataFrame
      │
      ├──────── table inspection
      └──────── graph view
```

The graph is a scientific history. Reading from left to right should explain
how the final DataFrame was made.

## Start from materialized data

Raw calculation folders are useful during data collection, but a reusable
Studio workflow should begin with a self-contained DataFrame source such as an
HDF dataset. Structures, energies, names, calculation paths, and other required
values should already be columns or materialized objects in that source.

The `Path` column records where a calculation came from. Downstream operations
should not silently reopen that folder to recover missing information. If a
required value is absent, make the missing data visible and fix the ingestion
or enrichment step.

## Treat every scientific decision as an operation

Filtering a failed calculation, extracting an adsorbate name, joining a clean
slab reference, calculating `adsE`, normalizing per adsorbate, and selecting a
surface family are scientific decisions. Each should be represented by an
edge with readable parameters.

This has several advantages:

- the input and output tables can both be inspected;
- the operation can be repeated after the source data changes;
- row losses are visible instead of being hidden in plotting code;
- another user can see the assumptions without reverse-engineering a figure;
- mistakes can be traced to the operation that introduced them.

Prefer several meaningful steps over one opaque operation that performs an
entire analysis. Do not split a simple expression into dozens of meaningless
nodes, either. A useful edge corresponds to one decision that you would mention
when explaining the method to a colleague.

## Preserve alternatives with branches

Do not overwrite one analysis choice with another. Branch from the last shared
DataFrame.

For example, one branch can retain single-adsorbate calculations for comparison
while another keeps multiple-adsorbate calculations for review. A third branch
can collect rows whose adsorbate atom count is unknown. These branches document
what happened to exceptional data instead of silently discarding it.

```text
all adsorption calculations
      ├── nads = 1 ──▶ graph-ready data
      ├── nads > 1 ──▶ multiple-adsorbate review
      └── unknown composition ──▶ unresolved rows
```

Branches are also the correct way to compare different filters, reference
schemes, surface families, or normalizations.

## Inspect before continuing

After an important edge, select its result node and check:

- the number of rows;
- the columns that were added or changed;
- missing values in required columns;
- units and normalization conventions;
- a few values that can be verified manually;
- whether excluded rows were captured in a review branch;
- whether the DataFrame still has the identity columns needed to trace rows
  back to their source.

A workflow that runs without an error is not automatically scientifically
correct. Studio provides traceability; the user still judges whether the
operation and its parameters represent the intended chemistry.

## Prepare the final DataFrame before plotting

A view should receive exactly the rows and columns that belong in the figure.
The plotting step may choose visual settings such as labels, colors, fonts,
axis limits, or axis direction. It should not perform hidden filtering,
reference matching, normalization, or scientific corrections.

If a graph looks wrong, inspect its source node first. If the source DataFrame
is wrong, fix or replace the upstream operation. If the source DataFrame is
correct, then adjust only the presentation settings in the view.

This separation ensures that a table export and a graph based on the same node
describe the same data.

## Keep comparisons scientifically comparable

Rows that share a label are not necessarily comparable. Before combining them,
make the required equivalence criteria explicit. Depending on the analysis,
these may include:

- the same surface facet;
- the same slab dimensions and layer count;
- equivalent geometry or adsorption coverage;
- the same energy and reference convention;
- the same units and normalization;
- compatible convergence and calculation status.

Create these conditions with upstream DataFrame operations. Do not rely on the
graph window to guess comparability.

## Use names that explain the workflow

Name nodes by what their DataFrames contain, not by an action that may be hard
to interpret later. Good examples are:

- `valid 211 adsorption calculations`;
- `single HCOO per 2x2x4 slab`;
- `adsE per adsorbate`;
- `unknown adsorbate composition`.

Edge labels should describe the decision, such as `exclude unconverged rows` or
`divide energy by nads`.

Short column names are useful in dense tables and plots, but they should remain
unambiguous. Record units and conventions in the workflow or project metadata.

## Save the recipe, not only the result

A Studio project saves root DataFrames and the operations needed to reproduce
derived nodes. This is intentional. The valuable artifact is not only the last
table or PNG; it is the recipe that explains how those outputs were obtained.

Save the project after meaningful changes. Keep the project JSON and its
neighboring HDF file together. When an older workspace is opened, save it in
the current V2 format before continuing development.

## A recommended working rhythm

For each analysis:

1. Open or add a trustworthy source DataFrame.
2. Inspect its schema, identities, structures, and missing values.
3. Add one explicit operation for the next scientific decision.
4. Run the workflow and inspect the resulting node.
5. Branch exceptional or alternative rows instead of losing them.
6. Repeat until one node contains the final graph-ready DataFrame.
7. Create a view from that node and adjust presentation only.
8. Save the V2 project and export the required table or figure.

## Common mistakes to avoid

- Editing the source table outside the workflow without recording the change.
- Hiding filters or calculations inside a plot.
- Combining calculations because their names look similar without checking
  geometry and reference conventions.
- Removing unusual rows without preserving a review branch.
- Using one very large operation whose intermediate decisions cannot be
  inspected.
- Treating a node box as proof that its DataFrame has been successfully
  materialized.
- Saving only screenshots or PNG files and losing the project that produced
  them.

The intended result is a workspace that another scientist can read like a
method: source data on the left, explicit decisions in the middle, and
inspectable tables and figures on the right.
