# Marine Debris Detection Lab

Notebook [08](../notebooks/08_visual_demo.ipynb) contains the Gradio research demo. Viewing the notebook, saved CSVs and numeric [figures](../results/yolo_detection/final_analysis/figures/) works offline without training or downloading data/weights. The live demo needs separately supplied licensed datasets and existing checkpoints. No demo or notebook was executed during this import.

## Run with existing research assets

1. In Colab, open Notebook 08 and review cells individually. Cell 0 installs `ultralytics==8.4.202` and unpinned `gradio`, mounts Drive, and sets `ROOT` to `/content/drive/MyDrive/MarineDebrisProject`. Use a compatible PyTorch/torchvision environment. For local execution, replace the Colab install/mount steps and set `ROOT` to your project location. Gradio is an optional demo dependency, absent from the core requirements and not a verified version lock.
2. Supply these existing assets relative to `ROOT`; the repository does not provide or download them:
   - `data/jlitter/J-Litter.zip` with `J-Litter/coco.json` and the original image paths.
   - `data/seaclear/archive.zip` with `Seaclear Marine Debris Dataset/dataset.json` and images.
   - `results/yolo_detection/jlitter_standard_baseline/weights/best.pt`.
   - `results/yolo_detection/multidomain/multidomain_2000_seed42/weights/last.pt`.
   - The repository's grouped J-Litter split, SeaClear site manifest and saved results tree.
3. Run the environment, catalog/model-loading and inference-engine cells (0–2). They select CUDA when available and otherwise CPU. The demo compares the original model with **seed 42**, not a three-seed ensemble.
4. Before running the UI cell (3), choose how to host it. The imported source prompts with `getpass`, then launches `share=True` with username `demo` and the temporary password. This creates a public Gradio tunnel when executed. For local-only use, change `share=True` to `share=False` in your working copy. Keep credentials out of notebooks, outputs and Git. Review [image licensing](asset-licensing.md) before enabling shared dataset previews.
5. Run cell 3 only after reviewing that launch choice. The research tab uses already loaded models and data. Skip cells 4–5 and the **Explore New Images** tab when avoiding additional model acquisition: those optional experiments instantiate `YOLOWorld("yolov8s-worldv2.pt")`, which can automatically download weights. Do not run Notebooks 00–06 to launch this saved-model demo.

## Walkthrough

The imported notebook defaults to confidence **0.05**. Pick a preset, adjust the slider, and click **Apply threshold** to rerun the current example. Preset labels describe curated behavior at chosen settings; outcomes can change with confidence.

| Button | Environment | Image ID |
| --- | --- | ---: |
| Both models succeed | J-Litter | 925 |
| Adaptation helps | Lokrum | 3046 |
| Adaptation worsens | Lokrum | 4660 |
| Both models fail | Lokrum | 3049 |
| False positives | J-Litter | 7960 |
| Marseille example | Marseille | 8279 |

Yellow denotes annotations, green matched predictions and red unmatched predictions. Per-image precision/recall use greedy one-to-one matching at IoU ≥ 0.50; inference NMS uses IoU 0.7. These threshold-dependent image statistics are different from dataset mAP. Timing is measured live and varies by hardware.

The environment picker, random-image button and specific-image selector explore the evaluation splits. The research results panel provides context; the authoritative aggregate is the saved [12-row repeated evaluation](../results/yolo_detection/multidomain/multidomain_repeated_results.csv). Image 3049 also appears in earlier qualitative exports with different prediction counts; use each table's threshold and sampling context rather than treating those records as interchangeable.

Uploads and YOLO-World are optional exploratory inference without held-out labels. Their confidence scores and architectures do not provide controlled evidence for the adaptation experiment. Use only images you have permission to process and share. Do not reuse temporary Gradio URLs as permanent demo links.
