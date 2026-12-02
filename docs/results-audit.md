# Results audit

This document records the original transfer snapshot. The [December 1 Drive refresh](drive-import-2026-12-01.md) supersedes its partial seed-training status and notebook/figure inventory; historical findings below are retained.

Historical `results/`, the J-Litter split and `transfer_manifest.json` were retained without rewriting. The archive contains 70 payload files and one manifest; the manifest lists all 70 and reports stripped notebook outputs.

Checks against saved artifacts:

- J-Litter: 9,569 train, 1,120 validation, 1,121 test; zero image-ID, filename or group intersections between splits.
- SeaClear: 8,610 unique image IDs. Bistrina 3,652, Jakljan 306 and Slano 239 are train; Lokrum 972 is validation; Marseille 3,441 is test. This agrees with `annotation_audit.json` and the zero-shot site image counts. The manifest cannot by itself establish temporal/frame independence.
- All six sampled training CSVs (25/100 SeaClear pilots, 100 J-Litter mixed-source sample, augmentation source 1,000, and both mixed-domain 1,000-image samples) contain unique image IDs and are subsets of the corresponding training manifest.
- All three classifier best-metric objects exactly match their highest-validation-F1 history entry: ResNet18 epoch 2, color-augmented ResNet18 epoch 2, EfficientNet-B0 epoch 4. TrashCan predictions contain 737 correct classifications of 1,204, consistent with saved accuracy.
- Training log lengths agree with requested maximum epochs except the 25-image run (6/20, patience 5; consistent with early stopping) and the explicitly incomplete mixed-domain seed-123 snapshot (6/15). Seed-42 mixed-domain has 15/15; these are not a completed repeated-seed study.
- Historical `args.yaml` and data YAML files retain original absolute `/content` paths, omitted weight references and generated dataset paths. Evaluation adapters sometimes alias train/val/test intentionally; never use these adapters as training datasets. Custom augmentation arguments include Python-specific serialization and require the notebook implementation. A YAML parser was unavailable locally; full parser/runtime validation was not performed.
- Earlier Marseille zero-shot JSON mAP50 is 0.1450727597; reconstruction/comparison tables use 0.1450718338. Lokrum mAP50-95 likewise differs slightly (0.0678350553 versus 0.0678349699). Preserve these as distinct historical evaluations, not corrections.

The archive timestamps extend to 2026-12-02; filenames and timestamps alone do not establish experiment chronology or completion. No metrics were recomputed by model inference and no missing implementation was added.
