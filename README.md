# WasteWise: Waste Image Classification with MobileNetV2

WasteWise is an image-classification project that assigns a waste photograph to one of six material categories. It uses TensorFlow/Keras and an ImageNet-pretrained MobileNetV2, with a frozen-backbone classification-head stage followed by selective fine-tuning. A FastAPI endpoint and a small static frontend provide an optional prediction interface.

This repository contains source code and selected, human-readable experiment evidence. Dataset images and trained model checkpoints are not included. See [data, attribution, and licensing](docs/data_and_licensing.md) before obtaining or using any data. No repository-wide software license is provided, so reuse rights for this project's code are not granted by this repository.

## Classes

The six class IDs are fixed and shared by the data pipeline, models, manifests, and API:

| Class ID | Class |
|---:|---|
| 0 | cardboard |
| 1 | glass |
| 2 | metal |
| 3 | paper |
| 4 | plastic |
| 5 | trash |

`trash` is the residual category for items that do not clearly belong to the five recyclable material classes. It should not be interpreted as a catch-all for every organic, textile, or mixed-waste image.

## Dataset and preprocessing

### Original dataset

The local original dataset contains 2,527 JPEG images at 512 × 384 pixels:

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |
| **Total** | **2,527** |

The existing split has 1,768 training, 379 validation, and 380 test images. `data_split_manifest.csv` preserves the image-level assignments. The images must be obtained separately and placed under `TrashType_Image_Dataset/`, with one class folder per label. Dataset rights and attribution are not asserted here; check the upstream source before use or redistribution.

### Dataset V2 supplemental experiment

Dataset V2 adds 871 supplemental candidates to the training split only, after excluding 11 audited same-class exact-duplicate entries. The retained candidates had no exact SHA-256 match against the original dataset or the locked 120-image external evaluation set. The original validation and test images and assignments are unchanged:

| Split | Original images | Supplemental images | Dataset V2 total |
|---|---:|---:|---:|
| Training | 1,768 | 871 | 2,639 |
| Validation | 379 | 0 | 379 |
| Test | 380 | 0 | 380 |

The added training images are distributed as follows: cardboard 429, glass 47, metal 90, paper 96, plastic 209, and trash 0. This increases the training max-to-min class-count ratio from 4.33 to 7.41; the supplemental data adds no Trash examples. Source-folder labels remain provisional, and some image-level rights have not been independently established. The exact combined split manifest is provided at `dataset_v2/combined_split_manifest.csv`; corresponding source images are not.

### Image pipeline

The TensorFlow pipeline decodes images as RGB, resizes them to 192 × 256 pixels (height × width), and converts pixel values to `float32` in `[0, 1]`. The MobileNetV2 model's rescaling layer maps inputs to `[-1, 1]`. Training class weights are calculated from training labels only. Validation and test data are built as separate splits.

## Model and training workflow

1. `cnn_model_mobilenetv2.py` builds the six-output MobileNetV2 classifier using ImageNet weights.
2. `train_mobilenetv2.py` trains the classification head while the base model is frozen.
3. `fine_tune_mobilenetv2.py` starts from the best head-training checkpoint and fine-tunes eligible layers among the final 30 MobileNetV2 layers, keeping BatchNormalization layers frozen.
4. Both stages use training-only class weights and use validation loss for early stopping and best-checkpoint selection.
5. Evaluation scripts report validation or test performance. Test results are retrospective: this original test split was used in earlier project comparisons, so it is not an untouched benchmark for future model selection.

Dataset V2 has separate scripts and output paths; it does not change the original pipeline's default behavior:

- `tensorflow_data_pipeline_v2.py` and `verify_dataset_v2.py`
- `train_mobilenetv2_v2.py` and `fine_tune_mobilenetv2_v2.py`
- `evaluate_test_mobilenetv2_v2.py`

The V2 fine-tuning stage uses the same class mapping and preprocessing, unfreezes the final 30 base layers except BatchNormalization layers, and selects checkpoints on validation loss. The V2 test evaluator reads only the original test rows.

## Results

### Original and Dataset V2 on the same local test split

| Model | Test accuracy | Macro F1 | Weighted F1 | Test loss |
|---|---:|---:|---:|---:|
| Original fine-tuned MobileNetV2 | **84.74%** | 0.8336 | 0.8478 | 0.5377 |
| Dataset V2 fine-tuned MobileNetV2 | **82.8947%** | 0.7960 | 0.8294 | 0.465015 |

Dataset V2 is **1.85 percentage points lower in accuracy** on the same 380-image original test split. It did not improve test accuracy. V2 validation accuracy was 83.38% (macro F1 0.7946; weighted F1 0.8315), compared with 84.70% validation accuracy for the original fine-tuned model.

Dataset V2 per-class test F1:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.8793 | 0.8500 | 0.8644 | 60 |
| glass | 0.8077 | 0.8289 | 0.8182 | 76 |
| metal | 0.7432 | 0.8871 | 0.8088 | 62 |
| paper | 0.8953 | 0.8652 | 0.8800 | 89 |
| plastic | 0.8923 | 0.7945 | 0.8406 | 73 |
| trash | 0.5789 | 0.5500 | 0.5641 | 20 |

Paper has the strongest V2 test F1 in this evaluation; Trash has the weakest and is a key limitation. The V2 result is a descriptive comparison, not evidence that supplemental images improve generalization.

### External RealWaste sample

The original fine-tuned model achieved **51.67% accuracy on a separate 120-image RealWaste sample** (20 images per mapped class). This small, balanced external sample is not a universal real-world accuracy estimate. Its collection environment and label definitions differ from the local data; the mapping of RealWaste “Miscellaneous Trash” to WasteWise `trash` is not independently established as equivalent. No V2 model evaluation on this external set is reported here.

Selected reports, confusion matrices, and plots are under [`results/`](results/). The external-sample context and class-wise analysis are in [`results/external_realwaste/`](results/external_realwaste/). Additional comparisons and limitations are documented in [model results and limitations](docs/model_results.md).

## Setup on Windows PowerShell

The recorded working environment used Python 3.13.14 and TensorFlow 2.22.0. From the repository root:

```powershell
py -3.13 -m venv .venv_tf
.\.venv_tf\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository does not include image datasets or model checkpoints. Obtain data from its source, follow its license and attribution terms, and place the original images in this layout:

```text
TrashType_Image_Dataset/
|-- cardboard/
|-- glass/
|-- metal/
|-- paper/
|-- plastic/
`-- trash/
```

Do not run `data_preprocessing.py` if you need to preserve the existing split: that script regenerates `data_split_manifest.csv`. With the original data and manifest present, run the original workflow:

```powershell
python train_mobilenetv2.py
python evaluate_validation_mobilenetv2.py
python fine_tune_mobilenetv2.py
python evaluate_validation_mobilenetv2_finetuned.py
python evaluate_test_mobilenetv2_finetuned.py
```

For Dataset V2, the combined manifest and all referenced original and supplemental image paths must be present. The supplemental source images need to be obtained and arranged so the relative paths in the manifest resolve. V2 training creates new outputs in `results_mobilenetv2_v2/` and refuses to overwrite existing stage output directories:

```powershell
python verify_dataset_v2.py
python train_mobilenetv2_v2.py
python fine_tune_mobilenetv2_v2.py
python evaluate_test_mobilenetv2_v2.py
```

The verification command decodes the split images and checks counts, class mapping, and class distributions. The test command evaluates the saved V2 checkpoint on the original test split; it does not train or tune.

### Optional API

The FastAPI application loads the original fine-tuned checkpoint from `results_mobilenetv2_finetuned/best_model.keras`. Place that checkpoint locally before starting the API:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the API documentation or `http://127.0.0.1:8000/app` for the static frontend. The checkpoint is intentionally excluded from Git.

## Repository layout

```text
TrashDetection/
|-- api/                              # FastAPI backend
|-- archive/                          # Historical experiment scripts and utilities
|-- dataset_v2/
|   |-- class_distribution.csv
|   `-- combined_split_manifest.csv
|-- docs/                             # Data, licensing, result, and limitation notes
|-- frontend/                         # Static browser interface
|-- results/
|   |-- dataset_v2/                   # Selected V2 reports, plots, and matrices
|   |-- external_realwaste/            # External-sample analysis
|   `-- original_mobilenetv2/          # Selected original-model results
|-- supplemental_datasets/            # Local-only source images; excluded from Git
|-- TrashType_Image_Dataset/           # Local-only original images; excluded from Git
|-- data_split_manifest.csv
|-- evaluate_test_mobilenetv2_v2.py
|-- requirements.txt
|-- tensorflow_data_pipeline.py
|-- tensorflow_data_pipeline_v2.py
|-- train_mobilenetv2.py
|-- train_mobilenetv2_v2.py
`-- verify_dataset_v2.py
```

Model checkpoints, per-image prediction exports, downloaded datasets, archives, local environment files, and detailed candidate manifests are excluded from Git. Human-readable reports and plots remain eligible for tracking.

## Limitations and future work

- **Class imbalance:** the original dataset contains only 137 Trash images; Dataset V2 adds none and increases the training class-count ratio.
- **Trash performance:** V2 test F1 is 0.5641, based on only 20 test images.
- **Possible label noise:** supplemental labels are provisional folder-based labels; image-level rights and some label decisions remain pending.
- **Domain shift:** the external RealWaste score is much lower than local test performance, but the sample is small and label mappings may differ.
- **Overfitting:** training histories show a train/validation gap; the original and V2 test scores should be interpreted in the context of prior comparisons on this test split.
- **Limited coverage:** image conditions, geography, capture devices, disposal settings, and class subtypes are not representative of all deployment environments.

Future work should use rights-cleared, label-reviewed, domain-matched photographs, improve Trash coverage, and evaluate on a larger independently collected test set that remains untouched during model development.
