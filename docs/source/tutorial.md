# Tutorial: Work With DataFrames In OnePiece Studio

## Install

```bash
conda env update -n OnePiece -f environment.yml --prune
conda activate OnePiece
pip install -e . -e ./ui
onepiece-studio doctor
```

## Launch

```bash
onepiece-studio workbench
```

Open a dataset directly when desired:

```bash
onepiece-studio workbench /path/to/table.csv
```

CSV, TSV, JSON, Parquet, and HDF DataFrames are supported.

## Understand The Graph

A rectangle is a DataFrame state. An arrow is a transformation. The arrow label
summarizes the operation that produces the next DataFrame.

Clicking a DataFrame node displays its table and schema in the lower panel.
Clicking a transformation edge displays its parameters in the right inspector.
Selecting a node does not create data or execute an operation.

## Create A Calculated Column

1. Select the source DataFrame.
2. Press **Transform DataFrame…**.
3. Choose **Calculate columns**.
4. Edit the edge parameters:

   ```json
   {
     "expressions": {
       "C": "A + B"
     }
   }
   ```

5. Press **Preview**.
6. Inspect the prospective table and the columns-added summary.
7. Press **Apply transformation**.

The result becomes a new DataFrame node. The source remains unchanged.

## Filter Rows

Create a **Filter rows** transformation and enter a pandas expression:

```json
{
  "expression": "converged == True and E.notna()"
}
```

The preview reports the input and output row counts before the filter is
materialized.

## Work With Names And Paths

Use **Split or extract text** for structured folder-name information:

```json
{
  "source": "Name",
  "target": "surface_ref",
  "separator": "/",
  "part": 2
}
```

No folder naming convention is assumed by the workbench. The operation is
configured explicitly for the current dataset.

## Merge DataFrames

1. Open both DataFrames.
2. Select both entries in the left DataFrames list using Shift/Cmd-click.
3. Choose **Merge or join DataFrames**.
4. Configure keys and cardinality:

   ```json
   {
     "how": "left",
     "on": ["material_id"],
     "validate": "many_to_one"
   }
   ```

5. Preview and apply the edge.

Cardinality errors are shown without replacing the last valid result.

## Use A Python Function

Choose **Apply Python function** for an operation that is clearer as pandas
code:

```python
def transform(df):
    result = df.copy()
    result["surface_ref"] = result["Name"].str.split("/").str[2]
    return result
```

The function must return a DataFrame. Studio asks for confirmation before
executing project Python code.

## Scientific Templates

The **Templates** menu provides optional starting expressions for scientific
calculations. A template creates an ordinary generic transformation edge. Map
its placeholder columns and variables to the current DataFrame, preview the
calculation, and apply it like any other operation.

## Save And Reopen

Press **Save project**. Keep the generated JSON and HDF files together. The JSON
contains the graph and operation parameters; the HDF contains safe JSON-encoded
DataFrame snapshots. Opening the project verifies the HDF checksum and restores
the graph, tables, parameters, and positions.

## Package QA

```bash
onepiece-studio qa
```

This verifies the bundled scientific reference dataset and backend calculations.
