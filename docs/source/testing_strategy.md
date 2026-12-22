# Testing Strategy For OnePiece Studio And Recipes

Testing reduces risk but cannot prove that scientific software has no bugs.
OnePiece therefore uses independent layers so a defect is caught as close as
possible to the boundary where it is introduced.

## Test packages

| Package/location | Responsibility |
|---|---|
| `tests/recipes` | Recipe catalogue contracts, equations and property-based tests |
| `tests/integration` | Folder ingestion through graph execution and scientific output |
| `tests/ui` | Real Tkinter widgets, inspector editing, background execution and rendered table state |
| existing `tests/test_*.py` | Focused backend modules and regression tests |

The UI tests use a real `Tk()` root and withdraw the window. They skip only when
the machine genuinely has no windowing system. Controller and backend behavior
must still be tested without Tk so headless CI does not hide scientific errors.

## Required tools

- `pytest`: test runner and fixtures;
- `pytest-timeout`: prevents UI/background deadlocks from hanging CI;
- `pytest-cov`: branch and line coverage measurement;
- `pytest-xdist`: optional isolated parallel execution for non-UI tests;
- `hypothesis`: randomized/property-based checks of equations and validation;
- `ruff`: static errors and consistent test code;
- `bandit`: security checks for filesystem and subprocess boundaries.

## Verification layers

1. Contract tests: schemas, roles, units, grains and recipe versions.
2. Unit tests: one parser, transform, validator or equation at a time.
3. Property tests: equations over many valid numerical inputs and invalid-edge
   generation.
4. Integration tests: crawl -> DataFrame -> ASE derivation -> recipe -> audit.
5. UI tests: widget edit -> graph mutation -> background execution -> displayed
   result.
6. Regression tests: every fixed bug receives a permanent minimal example.
7. Scientific fixtures: small hand-calculated examples with explicit references
   and units.
8. Real-data acceptance tests: opt-in local datasets, never required by public
   CI and never used to invent expected values.

## Commands

```bash
conda activate OnePiece

# Fast scientific and controller checks
PYTHONPATH=src:ui/src python -m pytest -q tests/recipes tests/integration tests/test_nodes.py

# Real Tkinter interaction tests. Each test gets a fresh process because macOS
# Tk can retain interpreter state after a window is destroyed.
python scripts/run_tk_ui_tests.py

# Coverage for the maintained test suite. Source paths avoid importing packages
# a second time merely to resolve a coverage target.
MPLCONFIGDIR=.tmp_mpl_cache XDG_CACHE_HOME=.tmp_mpl_cache \
  PYTHONPATH=src:ui/src python -m pytest \
  --cov=src/onepiece --cov=ui/src/onepiece_studio --cov-report=term-missing

# Parallel non-UI tests
PYTHONPATH=src:ui/src python -m pytest -n auto -m "not ui"

python -m ruff check src ui/src tests
```

UI tests run serially in isolated subprocesses because Tk owns one event loop
per process, macOS Tk can retain interpreter state after window destruction,
and the desktop worker uses background threads. They must not share an app
instance between tests.

## UI failure patterns and why earlier tests missed them

The Open Project incident exposed a distinction that must remain explicit:
testing a Python method is not the same as testing the user-facing control that
calls it. Record UI defects using the failure patterns below so the same cause
can be searched across every button, menu entry, shortcut and editor.

| Failure pattern | Underlying reason | Why a weaker test passes | Required regression test |
|---|---|---|---|
| Boundary bypass | A test calls `open_project()` or another callback directly instead of pressing the rendered widget. | The method can work while the button, menu command or binding is missing or incorrect. | Find the real widget, invoke it, complete its dialog path and assert visible state. |
| Callback replacement | A wiring test replaces the real callback with a recorder. | It proves only that Tk stored a callable; all real callback failures are mocked away. | Keep wiring inventory separate from a test that runs the unmodified callback. |
| Initial-state-only inventory | Buttons created only after selecting a node or opening an editor are absent from the initial window. | A hard-coded initial label set can claim “all buttons” while missing dynamic controls. | Enumerate controls in every reachable UI state, including both editors and inspector variants. |
| Unowned native dialog | A file dialog has no `parent=self.root`. | Mocked dialogs ignore window ownership; on macOS a real dialog may appear behind the application or behave as a separate window. | Assert the parent argument and run an opt-in native-dialog smoke test on macOS. |
| Unsafe native file filter | A compound or space-separated Tk `filetypes` pattern is translated to a nil macOS allowed-file type. | Mocking `askopenfilename` skips `Tk_GetOpenFileObjCmd`; Python cannot catch the resulting Objective-C abort. | Restrict every entry to one simple extension and assert the dialog options before native execution. |
| Non-visual geometry test | A withdrawn Tk root is used to make claims about visibility or screen position. | Widgets exist and can be invoked even when clipped, overlapped or not mapped to the display. | Deiconify the window, update layout, and assert mapped geometry at minimum and normal sizes. |
| Asynchronous result aliasing | Worker results do not carry the workspace/execution generation that created them. | A normal happy path has only one run, so stale results never arrive. | Start run A, replace the workspace, start run B, finish A last and prove A is ignored. |
| Stale contextual window | An editor remains open after its graph has been replaced. | Tests normally close the editor before opening another project. | Replace the workspace with every editor open and verify it is destroyed and references are cleared. |
| Silent early return | An enabled button returns when selection/input is missing without changing status or showing a message. | A wiring test records that the callback was entered and calls that success. | Press the button in every unavailable state and require disabled state or visible feedback. |
| Fixture mismatch | Synthetic projects do not contain the nodes, metadata or schema of the workspaces users actually open. | The artificial project exercises serialization but misses compatibility bugs in durable workspaces. | Press Open Project for every durable recipe fixture and assert graph, table, status and callback errors. |
| Long-lived process mismatch | Editable source changes while an already-running Tk process continues using imported old code. | A newly started pytest process passes although the user's existing window still runs the previous implementation. | Record package paths/version at startup and always restart the application for acceptance testing. |

For every UI action, the acceptance chain is:

```text
mapped control -> real callback -> dialog/selection -> state mutation
-> asynchronous completion -> rendered result/status -> no Tk callback exception
```

A test that stops before the end of this chain must be described as a unit or
wiring test, never as proof that the UI action works.

### Open Project crash root cause (28 November 2026)

The macOS diagnostic report recorded an unconditional process abort, not a
Python exception. The failing stack was
`Tk_GetOpenFileObjCmd -> setAllowedFileTypes`, followed by
`NSInvalidArgumentException: object cannot be nil`. The project dialog supplied
the combined filter string `*.onepiece.json *.json`; Tk translated one allowed
type to `nil` and AppKit terminated Python. Tests that replaced
`askopenfilename` never entered this native code and therefore all passed.

OnePiece Studio now uses an in-application Tk project browser. Its complete
user path—press Open Project, navigate, select a visible filename, press Open
selected, load and render—is controllable by the UI suite without replacing
the chooser. Remaining native dataset/save dialogs use one simple extension per
filter entry and have an option-contract regression test.

## Completion gate for a recipe

A recipe is not ready merely because its happy-path UI test passes. It needs:

- hand-calculated happy path;
- arbitrary column-name test;
- missing/null/non-numeric input tests;
- unit and grain mismatch tests;
- duplicate/unmatched reference tests when references are used;
- normalization tests;
- provenance and row-accounting assertions;
- project save/load round trip;
- one full UI interaction test for its shared editor path;
- regression tests for every discovered failure.

Coverage percentage is a diagnostic, not proof of correctness. High coverage
without scientific assertions can execute the wrong equation successfully.
