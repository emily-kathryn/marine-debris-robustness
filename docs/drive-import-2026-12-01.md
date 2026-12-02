# Development Drive refresh — December 1, 2026

Source account was verified in signed-in Chrome. Drive operations were read-only searches, folder inspection and selected downloads. The machine-readable [import manifest](drive-import-2026-12-01.json) records source folders, archive SHA-256 values, per-file hashes, transformations, destinations and preserved prior versions. The original `transfer_manifest.json` remains unchanged as the initial snapshot record.

Imported:

- Current `06_multidomain_training.ipynb`, `07_final_analysis.ipynb`, and `08_visual_demo.ipynb` from Colab Notebooks (Drive displayed modification times 5:14 PM, 5:23 PM and 5:49 PM respectively). Sources are unchanged; repository copies clear outputs and runtime metadata. Unmodified originals are kept under ignored `outputs/drive-import-2026-12-01/original-notebooks/`.
- `args.yaml` and complete `results.csv` for seeds 42, 123 and 456, plus repeated evaluations, seed summary and Marseille baseline verification. Weights folders, training batch images and other training outputs were not downloaded.
- Eight final-analysis CSVs and eight figure pairs (PNG/PDF). Four numeric chart pairs are in the regular results tree; four image-containing pairs are local-only under ignored outputs. See [asset licensing](asset-licensing.md).

Prior Notebook 06 and the partial seed-123 log are retained byte-for-byte under `docs/history/2026-12-01-before-drive/` with their repository-relative paths. Other pre-existing research artifacts were preserved, including the original individual seed-42 evaluation and both Notebook 04 versions. Identical files needed no backup. No datasets or weights were downloaded, dependencies installed, notebooks executed, models retrained, commits made or pushes performed.

## Focused validation

Each seed log has epochs 1–15. The repeated result table has exactly one row for each combination of seeds {42, 123, 456} and {J-Litter validation, J-Litter test, Lokrum, Marseille}. Seed summaries were compared to the mean, sample standard deviation, minimum, maximum and count of **mAP50–95**. Final percentage summaries match those aggregates multiplied by 100. Final model-comparison values were checked against the saved experimental source tables where available. Missing comparison cells remain missing.

The README distinguishes the original individual-run mAP50 table from the final mAP50–95 percentage summary. Saved numeric differences and exploratory use of Marseille remain limitations; three training seeds do not establish statistical significance across environments. The demo defaults to 0.05 confidence and uses seed 42; browser session settings may differ.

Run `python3 scripts/check_repository.py` for offline structure/CSV/Python-syntax and narrow credential-signature checks. Import hash/source checks and aggregate consistency were performed without executing notebook code. Runtime demo compatibility and scientific results were not independently reproduced. Earlier [validation](local-validation.md) and [results audit](results-audit.md) describe the original transfer; this refresh supersedes their partial-seed status.

Validation completed: repository structural check passed (17 JSON files, 14 notebooks including three ignored original downloads and one preserved notebook, 190 Python cells, 12 Python files and 45 CSVs, including the preserved partial log). No credential-signature matches. All 39 imported destination hashes and source hashes matched the manifest; notebook sources and preserved previous versions matched their originals. All eight PNGs passed chunk-CRC and compressed-payload checks. Raw notebook originals and eight image-containing figure files were confirmed Git-ignored. Markdown file links and `git diff --check` passed. No dependencies were installed; image integrity was checked with the standard library because Pillow is unavailable.
