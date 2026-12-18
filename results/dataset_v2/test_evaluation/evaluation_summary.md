# Dataset V2 test evaluation

- Checkpoint: `results_mobilenetv2_v2/finetuned/best_model.keras` (local; not included)
- Manifest: `dataset_v2/combined_split_manifest.csv`
- Evaluation date recorded by the run: 2026-12-18
- Test split: original WasteWise test rows only
- Test images: 380
- Class distribution: cardboard 60, glass 76, metal 62, paper 89, plastic 73, trash 20
- Correct / incorrect: 315 / 65
- Test loss: 0.465015
- Test accuracy: 82.8947%
- Macro precision / recall / F1: 0.7995 / 0.7960 / 0.7960
- Weighted precision / recall / F1: 0.8332 / 0.8289 / 0.8294

| Model on original 380-image test split | Accuracy |
|---|---:|
| Original fine-tuned MobileNetV2 | 84.74% |
| Dataset V2 fine-tuned MobileNetV2 | 82.8947% |
| Difference | -1.85 percentage points |

This is a descriptive same-split comparison. The original test split has been used in earlier model comparisons and should not be treated as an untouched benchmark for future model selection. No training or tuning was performed during this evaluation.

See `classification_report.txt`, `confusion_matrix.csv`, and `confusion_matrix.png` in this folder. Per-image predictions are intentionally not included in the public results copy.
