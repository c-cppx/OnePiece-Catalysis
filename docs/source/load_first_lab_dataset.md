# Load Your First Lab Dataset

Verify the environment first:

```bash
onepiece-studio doctor
onepiece-studio qa
```

Open the group dataset:

```bash
onepiece-studio workbench /path/to/your_dataset.hdf
```

CSV, TSV, JSON, Parquet, and HDF DataFrames are supported. A useful scientific
table commonly contains `Name`, an energy column such as `E`, provenance such as
`Path`, and an ASE structure column such as `struc` or `CONTCAR`.

## Inspect The Source Node

Click the source DataFrame node and check:

- the row and column count;
- column names and dtypes;
- index information;
- missing values in important columns;
- whether structure and energy columns are present.

Node selection is read-only. It displays the table without creating or running
an operation.

## Create A First Transformation

Select the source and press **Transform DataFrame…**. Start with a generic,
easily checked operation such as:

- filter `E.notna()`;
- rename one column;
- calculate `energy_per_atom = E / atom_count`;
- extract a path component from `Name`.

Preview the edge and check its input rows, output rows, and column changes. Apply
it only after the preview matches the intended pandas operation.

## Save The Project

Use **Save project** and keep the resulting JSON and HDF files together. Record
the source path, row count, important columns, and first successful
transformation for the project handoff.

If loading fails, check the path, HDF key, PyTables installation, and whether
object columns were serialized in the source environment.
