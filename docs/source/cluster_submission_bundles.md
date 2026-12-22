# Self-Contained Cluster Submission Bundles

This policy applies to application-level calculation campaigns created with
OnePiece, including Chapter 3 work in `OnePieceApplications`.

## Required bundle layout

Each campaign should materialize one transfer directory and one archive:

```text
campaign_submission_bundle/
  README.md
  preflight.sh
  stage.sh
  SHA256SUMS
  manifest.csv
  asset_manifest.json
  helpers/
  templates/
    run.py
    BWUNI.sh
  inputs/
    .../POSCAR
campaign_submission_bundle.tar.gz
```

Names may differ, but the ownership boundary must not: files outside the bundle
cannot be silently required for staging.

## Build requirements

1. Inventory every target, prepared input, template, helper, parameter, and
   external runtime dependency.
2. Generate structures and the job manifest from one declared generator.
3. Make the staging script consume the manifest.
4. Bundle exact copies of sourced helpers and execution/submission templates.
5. Inspect templates for missing imports, hard-coded paths/users, scheduler
   assumptions, and unintended chained submissions.
6. Write provenance with generator path, source inputs, parameters, target and
   exclusion counts, and scientific reasons for exclusions.
7. Generate checksums after the bundle is complete.

## Preflight requirements

Preflight must run without modifying the bundle and fail before staging when:

- a required command or bundled file is missing;
- a checksum differs;
- manifest columns are missing or targets are duplicated;
- a submit-ready manifest row lacks its prepared input;
- expected manifest or submit-ready counts differ;
- shell or Python templates have syntax errors.

Cluster-only scientific runtime requirements such as ASE, NumPy, VASP,
pseudopotential configuration, modules, and workspace commands must be stated
explicitly even when they cannot be fully exercised locally.

## Verification boundary

Do not validate only from the canonical source directory. The required test is:

1. Build the archive.
2. Extract it into a new temporary directory.
3. Run the extracted `preflight.sh`.
4. Run the extracted `stage.sh --dry-run` against an empty calculation root.
5. Stage without submission into that empty temporary root.
6. Count and inspect the created POSCAR, KPOINTS, run, and scheduler files.
7. Confirm that no original calculation folder, external helper, or input archive
   was accessed.

`--submit` is never part of local verification.

## User handoff

The handoff must lead with the single folder or archive to copy. It must include
exact commands for transfer, extraction, preflight, dry run, staging, and the
separate explicit submission step. If anything else must exist on the cluster,
list it as an external runtime requirement rather than an implicit assumption.
