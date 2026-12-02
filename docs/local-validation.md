# Local import and validation

This document records the original transfer snapshot. The [December 1 Drive refresh](drive-import-2026-12-01.md) supersedes its partial seed-training status and notebook/figure inventory; historical findings below are retained.

Imported `~/Downloads/marine_debris_transfer.zip` without overwriting existing files. The archive has 70 payload files plus `transfer_manifest.json` (71 entries; 5,601,794 uncompressed bytes). Archive SHA-256:

`4660db5ab27b2fdcca711b95f0bd6a86bfd7466e4ae7ce99c11349066f46027c`

All imported files, including both Notebook 04 versions and historical results/configurations/manifests, were retained byte-for-byte. The original repository dependency freeze is preserved as `requirements-legacy.txt`. No pre-existing uncommitted changes were present at import. No commits or pushes were made.

Run `python3 scripts/check_repository.py` for offline checks: 16 JSON files, 8 notebooks, 150 Python code cells, 9 Python files and 33 CSV files passed. Notebook checks validate basic structure and parse Python after omitting IPython commands (including shell continuations); they do not execute code. All imported notebooks have empty outputs, as the transfer manifest states. A narrow credential-signature scan found no matches; this is not a comprehensive secrets audit. `git diff --check` passed.

Dataset split/sample consistency and historical configuration caveats are recorded in [the results audit](results-audit.md). YAML received static inspection; no YAML parser or full notebook-schema validator was available. No dependencies were installed, no experiments executed, and no datasets or weights downloaded. Runtime compatibility and scientific results were not independently reproduced.
