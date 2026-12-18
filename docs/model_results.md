# Model results and limitations

## Same-split comparison

Both fine-tuned model scores below use the original 380-image WasteWise test split. The original test split was used in earlier project comparisons, so these results are retrospective and not an untouched benchmark for future model selection.

| Model | Test accuracy | Macro F1 | Weighted F1 | Test loss |
|---|---:|---:|---:|---:|
| Original MobileNetV2 | 84.74% | 0.8336 | 0.8478 | 0.5377 |
| Dataset V2 MobileNetV2 | 82.8947% | 0.7960 | 0.8294 | 0.465015 |

Dataset V2 is 1.85 percentage points lower in accuracy than the original model on the same test split. Its validation accuracy was 83.38%, compared with 84.70% for the original fine-tuned model.

## V2 per-class test results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.8793 | 0.8500 | 0.8644 | 60 |
| glass | 0.8077 | 0.8289 | 0.8182 | 76 |
| metal | 0.7432 | 0.8871 | 0.8088 | 62 |
| paper | 0.8953 | 0.8652 | 0.8800 | 89 |
| plastic | 0.8923 | 0.7945 | 0.8406 | 73 |
| trash | 0.5789 | 0.5500 | 0.5641 | 20 |

Trash remains the weakest V2 class by F1 and has only 20 test examples. The original model's Trash test F1 was 0.7317; the V2 value is 0.5641. This small-class result should be interpreted cautiously.

## External RealWaste sample

The original fine-tuned model scored 51.67% accuracy on a separate 120-image RealWaste sample, with 20 images per mapped class. The local generalization report records macro F1 of 0.4980. This is a limited sample, balanced by design, and not a universal real-world accuracy claim or an estimate of deployment prevalence.

Domain and label differences matter: RealWaste photographs were captured at landfill reception, while the local training data has different visual conditions. `Miscellaneous Trash` was mapped to WasteWise `trash`, but equivalence of those category definitions has not been independently reviewed. The sample is too small to characterize performance across deployment settings.

## Dataset and method limitations

- The original data is imbalanced; Trash represents 137 of 2,527 images.
- Dataset V2 adds 871 supplemental images to training only but adds no Trash images. Its training counts are cardboard 711, glass 397, metal 377, paper 512, plastic 546, and trash 96.
- Dataset V2 supplemental labels are provisional folder-based labels, and per-image rights/photographer notices are not independently verified.
- The original split is reused in both model results, and it has already informed earlier model comparisons.
- Training histories show a train/validation performance gap, which is an overfitting indicator but does not by itself prove a cause.
- Capture domain, lighting, clutter, occlusion, object condition, and category-definition shifts may affect performance.
- No Dataset V2 result on the external RealWaste sample is reported.

Use the copied reports, plots, and confusion matrices under `results/` for the underlying evidence. The source result folders and model checkpoints remain local and are excluded from Git.
