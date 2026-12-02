# Marine debris robustness

Research notebooks and historical artifacts for binary marine-debris classification and cross-dataset YOLO11n detection. The transfer contains 70 research files plus `transfer_manifest.json`; datasets, labels, checkpoints and generated figures are not included. Results below were checked against saved artifacts, not rerun.

## Methodology and layout

- `notebooks/00`–`03`: Colab setup, J-Litter classification, external image collection and TrashCan evaluation.
- `notebooks/04*`: J-Litter detection, SeaClear site evaluation and error analysis; both versions preserve historical work. See [notebook notes](docs/notebooks.md).
- `notebooks/05`: few-shot adaptation, source retention, weight interpolation and underwater augmentation.
- `notebooks/06`: mixed-domain training and repeated-seed work. Repeated-seed training is still running; Notebooks 07 and 08 are not implemented.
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

Sources: [augmentation evaluation](results/yolo_detection/generalization_experiments/augmentation_study/augmentation_evaluation.csv), [mixed-domain evaluation](results/yolo_detection/multidomain/multidomain_evaluation.csv). These are individual exported runs, not repeated-seed estimates. The mixed-domain seed-42 log contains 15/15 epochs; seed-123 contains only 6/15 in this snapshot. No aggregate or uncertainty estimate is claimed.

The 100-image SeaClear adaptation has high learning-check mAP50 (0.9081), but Marseille mAP50 falls to 0.0377 and J-Litter test mAP50 to 0.1708. The few-shot learning checks explicitly evaluate the training split and are not held-out generalization evidence. Mixed-source adaptation retains more J-Litter validation performance (0.6026 versus 0.1878 for SeaClear-only), but Marseille remains 0.0714. See the [generalization artifacts](results/yolo_detection/generalization_experiments/).

## Setup and reproduction

1. Use a separate Python environment with `requirements.txt` (direct dependencies); the original environment freeze is preserved as `requirements-legacy.txt`. See [notebook notes](docs/notebooks.md). Recent detection experiments use **Ultralytics 8.4.202** and **Albumentations 2.0.8**. Historical environments may differ; the dependency files are not a complete lock of every run.
2. Supply the original J-Litter, SeaClear and TrashCan images/annotations and appropriate pretrained or saved checkpoints separately. Preserve the included grouped/site splits and sampled image lists rather than resampling.
3. Open notebooks in numbered order and adapt their Colab `/content` and project-root paths to your environment before executing. The original notebooks include Drive mounting and dataset/model acquisition cells: review these manually; they are not required to inspect saved results offline.
4. For classification, use the saved `config.json`, histories and validation-F1 checkpoint selection. For detection, rebuild dataset layouts from the notebook logic/manifests and use each run's `args.yaml` and matching notebook augmentation implementation. Run evaluation with the original checkpoint and split, then compare exported metrics. The `*_test_yolo/data.yaml` files are evaluation adapters, not training recipes.
5. Preserve new runs separately from the historical `results/` tree. Finish repeated-seed training and export complete logs/evaluations before reporting seed averages.

## Limitations

This is an experiment snapshot, not a turnkey training package. Original YAML files intentionally retain absolute Colab paths; several reference omitted generated dataset layouts, train lists or weights. The custom augmentation serialization alone does not replace the notebook implementation. A baseline classification config is absent. Small numeric differences exist between earlier zero-shot JSON and reconstructed evaluation CSVs; both are preserved. Marseille appears in repeated model comparisons, so these exploratory comparisons do not establish an untouched final test estimate. No statistical improvement is established by the single-run results, and underwater augmentation did not improve saved target mAP50 over its control.

Run `python3 scripts/check_repository.py` for offline structural checks. See [results audit](docs/results-audit.md) and [local validation](docs/local-validation.md) for consistency checks and snapshot provenance. No training, dependency installation or dataset/weight download was performed during repository organization.
