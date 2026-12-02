# Notebook and source guide

The eight imported notebooks remain byte-for-byte unchanged from the transfer. They are research session records, not a linear pipeline to run unattended. Colab mount, download, package-install and Git push cells are historical operations: review cells individually before running. No Drive access is needed to inspect the repository's saved results.

| Notebook | Role |
| --- | --- |
| 00 | Colab/data setup, binary COCO conversion, grouped J-Litter splitting, and classification implementation/evaluation cells |
| 01 | Compares saved classification metrics and histories; its title does not imply a standalone training pipeline |
| 02 | External-image collection and inspection; optional network/image-search dependencies |
| 03 | Cross-dataset classification evaluation |
| 04 original | Full detection data conversion, baseline training, full-split evaluation and error analyses |
| 04 clean | Saved-result review plus optional object-summary and sampled-recall regeneration |
| 05 | Label/split audits, 25/100-image adaptation, interpolation, source retention, mixed-source and augmentation experiments |
| 06 | 1,000 + 1,000 image multi-domain preparation, training, evaluation and repeated-seed training |

07 and 08 are not implemented. Repeated-seed training is still running; the archive is a partial snapshot.

## Notebook 04 comparison

Both versions are retained at their original paths. The original has 25 nonempty code cells (1,960 source lines), including J-Litter and SeaClear YOLO dataset preparation, 30-epoch baseline training, full-split validation, annotation previews, failure/confidence analysis, figures, object-size/category analysis and sampled recall. The clean version has seven code cells (307 source lines): consolidated path setup, saved tables/figures, explicit recorded baseline values with saved-metric fallback, and disabled-by-default regeneration switches. Its consolidation and guarded regeneration are unique work; it does not replace the original training/conversion implementation. Keeping both avoids a lossy merge.

The clean notebook's reference to `04_yolo_detection(2).ipynb` is an older upload name; the preserved full implementation here is `04_yolo_detection.ipynb`. Notebook 04's proposed adaptation follow-up and Notebook 05's opening “no adaptation model”/“nothing ... runs model training” statements predate later cells. Notebook 05 actually contains training and evaluation implementations; those opening statements do not describe the whole transferred notebook.

## Source and dependencies

`src/data/convert_trashcan_binary.py`, `convert_jlitter_binary.py` and `split_jlitter.py` are extracted exactly from Notebook 00's embedded `script_code` strings (cells 19, 31 and 43, zero-based). They preserve conversion metadata and the actual grouped split implementation. Import their functions with explicit input/output paths for local use; their historical `__main__` defaults target Colab. Other `src/` packages remain original empty scaffolding: training and analysis implementations live in the notebooks.

`requirements.txt` lists direct dependencies, pinning the recent experiment versions Ultralytics 8.4.202 and Albumentations 2.0.8. Other package versions and CUDA/PyTorch combinations are not a verified environment lock. `requirements-legacy.txt` preserves the original repository freeze, including Ultralytics 8.4.164; it is historical environment evidence, not the recent experiment environment. Earlier notebooks use unpinned installation cells: select the intended experiment environment explicitly rather than allowing those cells to silently update it. `google.colab` is supplied by Colab; local execution requires adapting mount/path cells. Datasets, weights and credentials are intentionally absent.
