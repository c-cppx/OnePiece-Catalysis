# Repository Artifact Policy

OnePiece contains package source code, package tests, UI source code, Sphinx
documentation, and small fixtures needed to test or explain the package. Thesis
chapters, Chapter 3 figures, generated notebooks, project reports, local
analysis workspaces, and other applications of the package live outside this
repository. On the current workstation they are stored under
`/Users/dk2994/Desktop/git/OnePieceApplications`.

## Commit By Default

Commit source files:

```text
src/
ui/src/
tests/
docs/source/*.md
docs/source/conf.py
examples/*.py
scripts/*.py
```

Commit small fixtures that are required for tests or tutorials:

```text
src/onepiece/data/*.hdf
tests/data/
small CSV fixtures
small static images used directly by docs
```

## Commit Selectively

Commit generated figures only when they are directly referenced by docs and
small enough to be practical:

```text
docs/source/_static/worked_examples/
docs/source/_static/screenshots/
```

Keep generated notebooks, thesis deliverables, project reports, and local study
outputs in an external application workspace:

```text
/Users/dk2994/Desktop/git/OnePieceApplications/notebooks/
/Users/dk2994/Desktop/git/OnePieceApplications/local/
/Users/dk2994/Desktop/git/OnePieceApplications/reports/
/Users/dk2994/Desktop/git/OnePieceApplications/scripts/thesis_workflow/
/Users/dk2994/Desktop/git/OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/
```

Small package-facing examples may remain in `examples/` only when they are
generic and do not encode a private thesis dataset, chapter workflow, local path,
or generated research output.

## Do Not Commit By Default

Avoid committing build outputs:

```text
docs/build/
docs/onepiece_documentation_html.zip
```

Avoid committing temporary LaTeX outputs:

```text
*.aux
*.log
*.out
*.toc
*.nav
*.snm
*.fls
*.fdb_latexmk
```

Avoid committing Python cache and local OS files:

```text
__pycache__/
*.pyc
.DS_Store
.pytest_cache/
```

Avoid committing large raw DFT files unless they are explicitly licensed and
needed as fixtures:

```text
CHGCAR
WAVECAR
DOSCAR
vasprun.xml
OUTCAR
```

Avoid committing private or project-specific application internals:

```text
local/
notebooks/
reports/
scripts/thesis_workflow/
scripts/cluster_submission/
docs/reports/
docs/presentation/
docs/ui_test_artifacts/
src/onepiece/workflows/thesis.py
tests/test_thesis_workflow.py
tests/test_convergence_appendix.py
tests/test_validation_reports.py
```

These files may exist in an external application workspace, but they are not
part of the distributable `onepiece` package or the public default test suite.

## External Data

Published DFT data should first be staged outside the package source tree,
normalized, and saved as a managed OnePiece dataset with provenance. Commit only
the minimal derived fixture if redistribution is allowed.

For example:

```text
external_data/article_slug/raw/          not committed
external_data/article_slug/processed/    not committed
src/onepiece/data/article_subset.hdf     committed only if license permits
docs/source/article_worked_example.md    committed
```

## Practical Rule

If a file is expensive to regenerate but not scientifically required by the
package, store it as a release artifact rather than in git.

If a file is required to make a tutorial reproducible, keep the smallest useful
version and document how it was generated.
