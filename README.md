# Marine debris robustness

Research notebooks and historical artifacts for binary marine-debris classification and cross-dataset YOLO11n detection. The original transfer contains 70 research files plus `transfer_manifest.json`. A read-only Drive refresh on December 1, 2026 adds current Notebooks 06–08, completed repeated-seed results, final-analysis tables and research figures. Datasets and checkpoints remain external. Results below were checked against saved artifacts, not rerun. See [import provenance](docs/drive-import-2026-12-01.md).

## Methodology and layout

- `notebooks/00`–`03`: Colab setup, J-Litter classification, external image collection and TrashCan evaluation.
- `notebooks/04*`: J-Litter detection, SeaClear site evaluation and error analysis; both versions preserve historical work. See [notebook notes](docs/notebooks.md).
- `notebooks/05`: few-shot adaptation, source retention, weight interpolation and underwater augmentation.
- `notebooks/06`: mixed-domain training and completed repeated-seed work (42, 123, 456; 15 epochs each). `07` assembles final analysis and figures; `08` implements the interactive research demo. See [demo instructions](docs/demo.md).
- `results/`: saved metrics, training logs, original run arguments and sample manifests. `data/jlitter/splits/` stores the grouped split. `src/data/` contains converters and the grouped splitter extracted from Notebook 00; experimental training and evaluation implementations remain in notebooks. `configs/` is reserved; historical configurations stay with their runs.

J-Litter uses grouped train/validation/test splits of 9,569/1,120/1,121 images, with no shared image IDs, filenames or groups across splits. Detection maps source and target debris categories to one class. SeaClear uses Bistrina/Jakljan/Slano for training (4,197 images), Lokrum for validation (972), and Marseille for testing (3,441). Category equivalence and frame-level grouping still require manual review.

## Verified saved results

Classification best-validation F1 is 0.8774 for ResNet18, 0.8687 with color augmentation, and 0.9014 for EfficientNet-B0. Each `best_metrics.json` matches the highest-validation-F1 epoch in its five-epoch history. The saved external TrashCan evaluation has accuracy 0.6121 and F1 0.7171 on 1,204 images; classification and detection metrics are separate tasks.

Detection mAP50 from the exported evaluation tables:

| Model | J-Litter test | Lokrum | Marseille |
| --- | ---: | ---: | ---: |
| Original J-Litter baseline | 0.6132 | 0.1324 | 0.1451 |
| Standard augmentation control | 0.5994 | 0.1229 | 0.1401 |
| Underwater augmentation | 0.5976 | 0.1101 | 0.1099 |
| Mixed-domain 2,000-image model (seed 42, last checkpoint) | 0.5890 | 0.1495 | 0.1454 |

Sources: [augmentation evaluation](results/yolo_detection/generalization_experiments/augmentation_study/augmentation_evaluation.csv), [mixed-domain evaluation](results/yolo_detection/multidomain/multidomain_evaluation.csv). The table above retains the individual-run **mAP50** comparison. The completed three-seed analysis below uses **mAP50–95**; these metrics must not be interchanged. The earlier partial seed-123 log is preserved in [snapshot history](docs/history/2026-12-01-before-drive/).

Repeated-seed multi-domain **mAP50–95 (%)**, mean ± sample standard deviation across seeds 42, 123 and 456:

| Evaluation split | Original baseline | Multi-domain mean ± SD |
| --- | ---: | ---: |
| J-Litter validation | 51.66 | 46.62 ± 0.18 |
| J-Litter test | 43.32 | 40.21 ± 0.12 |
| Lokrum | 6.78 | 8.09 ± 0.37 |
| Marseille | 7.10 | 8.02 ± 0.71 |

Sources: [12 seed/split evaluations](results/yolo_detection/multidomain/multidomain_repeated_results.csv), [seed summary](results/yolo_detection/multidomain/multidomain_seed_summary.csv), and [final model comparison](results/yolo_detection/final_analysis/overall_model_comparison_percent.csv). Multi-domain target means are higher while source performance falls. Three seeds quantify run variation; they do not establish statistical significance or uncertainty over new sites. The baseline is a single model, and these SDs are not confidence intervals.

[Research charts](results/yolo_detection/final_analysis/figures/) include PNG/PDF exports. Image-containing figure pairs are imported locally under Git-ignored `outputs/research-figures/final_analysis/figures/`; see [asset licensing](docs/asset-licensing.md) before redistribution.

The 100-image SeaClear adaptation has high learning-check mAP50 (0.9081), but Marseille mAP50 falls to 0.0377 and J-Litter test mAP50 to 0.1708. The few-shot learning checks explicitly evaluate the training split and are not held-out generalization evidence. Mixed-source adaptation retains more J-Litter validation performance (0.6026 versus 0.1878 for SeaClear-only), but Marseille remains 0.0714. See the [generalization artifacts](results/yolo_detection/generalization_experiments/).

## Setup and reproduction

1. Use a separate Python environment with `requirements.txt` (direct dependencies); the original environment freeze is preserved as `requirements-legacy.txt`. See [notebook notes](docs/notebooks.md). Recent detection experiments use **Ultralytics 8.4.202** and **Albumentations 2.0.8**. Historical environments may differ; the dependency files are not a complete lock of every run.
2. Supply the original J-Litter, SeaClear and TrashCan images/annotations and appropriate pretrained or saved checkpoints separately. Preserve the included grouped/site splits and sampled image lists rather than resampling.
3. Open notebooks in numbered order and adapt their Colab `/content` and project-root paths to your environment before executing. The original notebooks include Drive mounting and dataset/model acquisition cells: review these manually; they are not required to inspect saved results offline.
4. For classification, use the saved `config.json`, histories and validation-F1 checkpoint selection. For detection, rebuild dataset layouts from the notebook logic/manifests and use each run's `args.yaml` and matching notebook augmentation implementation. Run evaluation with the original checkpoint and split, then compare exported metrics. The `*_test_yolo/data.yaml` files are evaluation adapters, not training recipes.
5. Preserve new runs separately from the historical `results/` tree. Use the saved completed seed evaluations and their exact splits/checkpoint choices when comparing results; do not retrain to inspect them.

## Limitations

This is an experiment snapshot, not a turnkey training package. Original YAML files intentionally retain absolute Colab paths; several reference omitted generated dataset layouts, train lists or weights. The custom augmentation serialization alone does not replace the notebook implementation. A baseline classification config is absent. Small numeric differences exist between earlier zero-shot JSON and reconstructed evaluation CSVs; both are preserved. Marseille appears in repeated model comparisons, so these exploratory comparisons do not establish an untouched final test estimate. No statistical significance is established by the saved runs, and underwater augmentation did not improve saved target mAP50 over its control.

Run `python3 scripts/check_repository.py` for offline structural checks. See [results audit](docs/results-audit.md) and [local validation](docs/local-validation.md) for consistency checks and snapshot provenance. No training, dependency installation or dataset/weight download was performed during repository organization.
