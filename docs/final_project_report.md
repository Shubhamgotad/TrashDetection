# WasteWise: Deep-Learning-Based Waste Image Classification

## Final Technical Project Report

### Abstract

WasteWise is a six-class image-classification project developed with Python, TensorFlow/Keras, and MobileNetV2. The work progressed from custom convolutional neural network (CNN) experiments to ImageNet transfer learning, then to a controlled supplemental-data experiment (Dataset V2). The original dataset contains 2,527 images divided into stratified training, validation, and test subsets of 1,768, 379, and 380 images. The final original MobileNetV2 model achieved 84.74% accuracy on the original test split. Dataset V2 added 871 supplemental images to training while preserving the original validation and test images and assignments; its fine-tuned model achieved 82.8947% (315/380) on that same test split. Thus, the supplemental-data experiment did not improve test accuracy. A separate 120-image external RealWaste sample produced 51.67% accuracy and macro F1 of 0.4980 for the original model, indicating a substantial observed cross-domain performance gap. Dataset V2 did not undergo external RealWaste evaluation. Results are constrained by class imbalance, provisional supplemental labels and image-level rights caveats, a small external sample, and repeated use of the original test split during earlier model comparisons.

## Table of Contents

1. [Project scope and class definition](#1-project-scope-and-class-definition)
2. [Data and partitioning](#2-data-and-partitioning)
3. [Preprocessing and training design](#3-preprocessing-and-training-design)
4. [Exploratory CNN experiments](#4-exploratory-cnn-experiments)
5. [Original MobileNetV2 experiment](#5-original-mobilenetv2-experiment)
6. [Dataset V2 curation and integration](#6-dataset-v2-curation-and-integration)
7. [Dataset V2 MobileNetV2 training](#7-dataset-v2-mobilenetv2-training)
8. [Classification metrics](#8-classification-metrics)
9. [Evaluation results](#9-evaluation-results)
10. [Original versus Dataset V2 comparison](#10-original-versus-dataset-v2-comparison)
11. [External RealWaste evaluation](#11-external-realwaste-evaluation)
12. [Critical analysis](#12-critical-analysis)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [Data attribution and licensing](#14-data-attribution-and-licensing)
15. [Conclusion](#15-conclusion)

## 1. Project scope and class definition

WasteWise classifies an input photograph into one of six material categories. The class IDs remained stable throughout the project:

| Class ID | Category |
|---:|---|
| 0 | cardboard |
| 1 | glass |
| 2 | metal |
| 3 | paper |
| 4 | plastic |
| 5 | trash |

`trash` is intended as a residual category for items that do not clearly belong to one of the five recyclable material classes. It is not necessarily equivalent to every source dataset's “mixed waste,” “general garbage,” or “miscellaneous” category. Category crosswalks therefore require care.

The project objective was to compare practical image-classification approaches and assess how a supplemental real-world image collection affected results under a preserved local test protocol. This report documents completed work and saved evidence only; it does not describe a new training or evaluation run.

## 2. Data and partitioning

### 2.1 Original dataset

The original local collection contains 2,527 JPEG images at 512 × 384 pixels. Its source-folder counts are:

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |
| **Total** | **2,527** |

The split was generated using two stratified `train_test_split` operations with `random_state=42`: first reserving 30% for held-out data, then splitting that portion equally between validation and test. The resulting saved manifest contains 1,768 training, 379 validation, and 380 test rows. The manifest, rather than a newly generated split, is the source of truth for subsequent runs.

| Split | Images | Share (approx.) |
|---|---:|---:|
| Training | 1,768 | 70% |
| Validation | 379 | 15% |
| Test | 380 | 15% |

The full source class distribution and split assignments are documented in [`data_split_manifest.csv`](../data_split_manifest.csv). The class totals by split are also summarized in the [original model report tables](../results/original_mobilenetv2/fine_tuned/test_report.txt).

### 2.2 Split discipline and evaluation history

Training scripts fit on the training partition and use validation loss for stopping and checkpoint selection. The final evaluation scripts use the test partition after training. However, the saved project record also states that the original test split was used in earlier model comparisons. The original and Dataset V2 test metrics are therefore retrospective results on a reused split, not a pristine benchmark for future model selection. No claim of an untouched test set is made here.

## 3. Preprocessing and training design

### 3.1 Image pipeline

The TensorFlow input pipeline decodes JPEG files to three-channel RGB, converts integer pixels to `float32` in `[0, 1]`, resizes images to 192 × 256 pixels (height × width), and batches them for model input. The MobileNetV2 model graph includes a rescaling layer that maps `[0, 1]` values to `[-1, 1]`, the expected range for the selected application model.

The original MobileNetV2 architecture includes training-aware augmentation layers: horizontal random flip, random rotation with factor 0.1, and random zoom with factor 0.1. Keras applies these augmentation layers during training and uses inference behavior during validation and prediction. The classifier head uses global average pooling, dropout (0.3), a 128-unit ReLU dense layer, additional dropout (0.2), and a six-unit softmax output.

The saved training scripts calculate balanced class weights from training labels only and apply them to training examples. Validation data is not class-weighted. This changes the loss contribution of minority classes without changing their actual sample count or adding visual diversity.

### 3.2 Metrics

For a given class, true positives (TP), false positives (FP), and false negatives (FN) yield:

\[
\operatorname{Precision} = \frac{TP}{TP + FP}
\]

\[
\operatorname{Recall} = \frac{TP}{TP + FN}
\]

\[
F_1 = 2 \cdot \frac{\operatorname{Precision} \cdot \operatorname{Recall}}
{\operatorname{Precision} + \operatorname{Recall}}
\]

Overall accuracy is:

\[
\operatorname{Accuracy} =
\frac{\text{number of correct predictions}}
{\text{number of evaluated examples}}
\]

Macro averages weight each class equally, while weighted averages account for class support. Confusion matrices below use rows as true classes and columns as predicted classes, in the fixed class-ID order.

## 4. Exploratory CNN experiments

The project first explored custom CNN architectures before adopting MobileNetV2. The archived sequence varied convolutional depth, augmentation, pooling, normalization, dropout, and class weighting:

| Experiment | Recorded evaluation | Saved result | Architectural progression |
|---|---|---:|---|
| CNN V1 | Original test split, 380 images | 55.26% accuracy; macro F1 0.5405; weighted F1 0.5477 | Three convolution/max-pooling blocks (32, 64, 128 filters), flattening, dense classifier. |
| CNN V2 | Original test split, 380 images | 57.89% accuracy; macro F1 0.5041; weighted F1 0.5665 | Added random flip/rotation/zoom, global average pooling, and dropout. |
| CNN V3 | Original test split, 380 images | 60.79% accuracy; macro F1 0.5753; weighted F1 0.6080 | Reused the V2 architecture and added training-only class weights. |
| CNN V4 | Validation split, 379 images | 49.34% validation accuracy; macro F1 0.4552; weighted F1 0.4482 | Four convolutional blocks (32–256 filters), batch normalization, global average pooling, and dropout 0.4. |
| CNN V5 | Validation split, 379 images | 52.77% validation accuracy; macro F1 0.5029; weighted F1 0.5169 | Three convolutional blocks with batch normalization, global average pooling, and dropout 0.3. |

The V1–V3 figures come from saved test classification reports; V4 and V5 figures come from saved validation reports. Because the evaluation split differs for V4/V5, these values should not be read as a single controlled leaderboard. Earlier experiments were useful in motivating transfer learning, but they do not establish that each architecture change alone caused a performance difference.

Implementation and result artifacts are available under [`archive/experiments/`](../archive/experiments/), including the [V1 report](../archive/experiments/v1/results/classification_report.txt), [V2 report](../archive/experiments/v2_v3/results_v2/classification_report.txt), [V3 report](../archive/experiments/v2_v3/results_v3/classification_report.txt), [V4 validation report](../archive/experiments/v4/results_v4/validation_classification_report.txt), and [V5 validation report](../archive/experiments/v5/results_v5/validation_classification_report.txt).

## 5. Original MobileNetV2 experiment

### 5.1 Transfer learning and frozen-head training

The selected model uses an ImageNet-pretrained MobileNetV2 feature extractor without its original top classifier. The base is initially frozen so the new six-class head can learn a task-specific decision layer while reusing general visual features. The model was compiled with Adam at learning rate 0.001 and sparse categorical cross-entropy. Batch size is 16. The configured maximum was 20 epochs, with early stopping on validation loss after five epochs without improvement and best-checkpoint saving on minimum validation loss.

The saved training history contains 10 epochs. The minimum validation loss was 0.5140 at epoch 5, with validation accuracy 0.8391. The selected frozen-head checkpoint is therefore the validation-loss best checkpoint, not the last epoch.

### 5.2 Fine-tuning

Fine-tuning started from the frozen-head best checkpoint. The final 30 eligible layers of the nested MobileNetV2 base were made trainable, while BatchNormalization layers remained frozen. The classification head remained trainable. Adam used learning rate \(1 \times 10^{-5}\); the loss remained sparse categorical cross-entropy. The configured maximum was 15 epochs, with the same five-epoch validation-loss patience and best-checkpoint selection.

The saved fine-tuning history contains 9 epochs. Its minimum validation loss, 0.5025, occurred at epoch 4, with validation accuracy 0.8470. The best-validation-loss checkpoint was used for the reported original test evaluation.

### 5.3 Saved per-epoch history

Values below are read from the saved `history.json` files and rounded to four decimal places. Training accuracy/loss are recorded during the weighted training input; validation metrics are from the unweighted validation split.

#### Original frozen-head stage

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.8961 | 0.6917 | 0.5792 | 0.7968 |
| 2 | 0.4728 | 0.8201 | 0.5907 | 0.7916 |
| 3 | 0.3737 | 0.8654 | 0.5410 | 0.8391 |
| 4 | 0.3148 | 0.8846 | 0.5629 | 0.7889 |
| 5 | 0.2609 | 0.9123 | **0.5140** | 0.8391 |
| 6 | 0.2210 | 0.9225 | 0.6028 | 0.8232 |
| 7 | 0.1938 | 0.9310 | 0.5620 | 0.8443 |
| 8 | 0.1995 | 0.9293 | 0.5453 | 0.8232 |
| 9 | 0.1459 | 0.9434 | 0.5478 | 0.8417 |
| 10 | 0.1095 | 0.9621 | 0.5959 | 0.8179 |

#### Original fine-tuning stage

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.1631 | 0.9434 | 0.5326 | 0.8259 |
| 2 | 0.1440 | 0.9446 | 0.5270 | 0.8417 |
| 3 | 0.1381 | 0.9480 | 0.5387 | 0.8364 |
| 4 | 0.0983 | 0.9644 | **0.5025** | 0.8470 |
| 5 | 0.0971 | 0.9740 | 0.5181 | 0.8575 |
| 6 | 0.0903 | 0.9689 | 0.5159 | 0.8470 |
| 7 | 0.0751 | 0.9734 | 0.5154 | 0.8470 |
| 8 | 0.0769 | 0.9751 | 0.5160 | 0.8496 |
| 9 | 0.0631 | 0.9819 | 0.5443 | **0.8628** |

The callback monitored validation loss, not validation accuracy. Consequently, the minimum-loss checkpoint is epoch 4 even though the recorded validation accuracy is numerically highest at epoch 9. Training loss falls markedly over fine-tuning while validation loss rises after epoch 4; this is consistent with an overfitting risk, but it does not by itself identify the cause. The plots are available as [frozen-head accuracy](../results_mobilenetv2/accuracy_plot.png), [frozen-head loss](../results_mobilenetv2/loss_plot.png), [fine-tuning accuracy](../results/original_mobilenetv2/fine_tuned/accuracy.png), and [fine-tuning loss](../results/original_mobilenetv2/fine_tuned/loss.png).

## 6. Dataset V2 curation and integration

### 6.1 Source and review

Dataset V2 used the Recyclable Waste Image Dataset v1, attributed by its publisher to Joao Alves and declared at dataset level as CC BY 4.0. The extracted archive contained 989 valid JPEGs (the source documentation states 1,000). The local audit reports source-folder totals of 432 Cardboard, 49 Glass, 95 Metal, 98 Paper, and 315 Plastic.

The curation and duplicate-prevention sequence was:

1. Two exact SHA-256 duplicates of the original WasteWise dataset were excluded.
2. All 105 Plastic-folder images whose filenames began `CWMF_Cardboard` were quarantined rather than automatically relabeled. Filename/folder conflict is a review signal, not proof of the correct class.
3. Four `CWMF_Papel` images were retained under their existing Paper folder label.
4. Twenty-eight perceptual-hash comparisons were manually reviewed and recorded as `DISTINCT`; perceptual similarity was not treated as an automatic duplicate decision.
5. The remaining 882 candidates were checked for internal exact duplicates. Eleven two-path, same-class duplicate groups were found, with no conflicting-label groups. One deterministic duplicate member per group was excluded.
6. The final 871 retained supplemental candidates were assigned to Training only. The V2 audit reports no remaining exact SHA-256 match against the original dataset or the locked 120-image RealWaste set.

Candidate accounting is \(989 - 2 - 105 - 11 = 871\). The 11 are duplicate candidate entries removed after the 882-candidate stage. The original image files and locked RealWaste set were not modified.

### 6.2 Split and class counts

| Split | Original images | Supplemental images | Dataset V2 total |
|---|---:|---:|---:|
| Training | 1,768 | 871 | 2,639 |
| Validation | 379 | 0 | 379 |
| Test | 380 | 0 | 380 |

| Class | Original training | Supplemental training | Dataset V2 training |
|---|---:|---:|---:|
| cardboard | 282 | 429 | 711 |
| glass | 350 | 47 | 397 |
| metal | 287 | 90 | 377 |
| paper | 416 | 96 | 512 |
| plastic | 337 | 209 | 546 |
| trash | 96 | 0 | 96 |
| **Total** | **1,768** | **871** | **2,639** |

Supplemental images were not added to validation or test so those sets would remain unchanged for a direct, same-image comparison with the original experiment. This avoided introducing a different evaluation distribution or allowing the added source to influence model selection through new held-out examples. It does not eliminate the limitation that the original test split had already informed earlier comparisons.

The Dataset V2 manifest preserves `source_dataset` and `label_status` per row. Supplemental labels remain provisional folder-based labels and must not be interpreted as image-by-image verified ground truth.

### 6.3 Duplicate handling and leakage controls

Exact duplicate checks used SHA-256. The initial source audit compared the new images against the original 2,527 images and the locked 120-image external set, finding two exact duplicates with the original dataset and none with the locked set. Perceptual-hash candidates were subject to manual visual review; all 28 reviewed comparisons were recorded `DISTINCT`. A subsequent V2 internal SHA-256 audit identified 11 same-class duplicate pairs among supplemental candidates. Removing one entry from each pair resulted in 871 supplemental rows.

These controls reduce known exact-duplicate contamination and preserve separation from the locked external images. They do not prove that there are no visually similar images beyond the checked perceptual candidates, nor do they establish label correctness.

## 7. Dataset V2 MobileNetV2 training

Dataset V2 used separate scripts and the same class IDs, model family, image dimensions, normalization, augmentation approach, and training/validation separation. Training outputs and saved configurations record batch size 16, Adam, sparse categorical cross-entropy, class weights derived from Dataset V2 training labels only, and validation-loss checkpointing. The maximum epoch counts were 20 for the frozen-head stage and 15 for fine-tuning; both used early stopping with patience 5.

The V2 fine-tuning configuration unfreezes the final 30 MobileNetV2 base layers except BatchNormalization layers, which remain frozen. Fine-tuning uses Adam at \(1 \times 10^{-5}\); the frozen-head stage uses Adam at 0.001. The class-weight calculation assigns Trash a weight of approximately 4.5816 because there are only 96 Trash training images among 2,639.

### 7.1 Frozen-head training history

The minimum validation loss was 0.5311 at epoch 4 (validation accuracy 0.8100). The saved history ends at epoch 9; the five later epochs after the best validation loss are consistent with the configured patience stopping behavior.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.9805 | 0.6540 | 0.6887 | 0.7625 |
| 2 | 0.6202 | 0.7620 | 0.6655 | 0.7810 |
| 3 | 0.5169 | 0.7920 | 0.6122 | 0.7942 |
| 4 | 0.5026 | 0.8030 | **0.5311** | 0.8100 |
| 5 | 0.3911 | 0.8386 | 0.5928 | 0.8179 |
| 6 | 0.3297 | 0.8662 | 0.5855 | 0.8074 |
| 7 | 0.3231 | 0.8678 | 0.5662 | 0.8259 |
| 8 | 0.2579 | 0.8920 | 0.5394 | **0.8391** |
| 9 | 0.2372 | 0.9045 | 0.5642 | 0.7995 |

### 7.2 Fine-tuning history

The minimum validation loss was 0.4993 at epoch 2 (validation accuracy 0.8338). The saved history contains seven epochs. Validation accuracy peaked at 0.8443 at epochs 3 and 4, but those epochs had higher validation loss; best-checkpoint selection followed the configured validation-loss criterion.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.3309 | 0.8659 | 0.5583 | 0.8179 |
| 2 | 0.2930 | 0.8882 | **0.4993** | 0.8338 |
| 3 | 0.2550 | 0.8977 | 0.5158 | **0.8443** |
| 4 | 0.2238 | 0.9068 | 0.5263 | **0.8443** |
| 5 | 0.2103 | 0.9166 | 0.5176 | 0.8417 |
| 6 | 0.1985 | 0.9235 | 0.5197 | 0.8364 |
| 7 | 0.1708 | 0.9303 | 0.5658 | 0.8285 |

The gap between training and validation metrics and the rise in validation loss after epoch 2 are overfitting indicators. They do not prove that the supplemental data itself caused poorer generalization; source composition, provisional labels, class imbalance, and the fixed training procedure are also relevant. The fine-tuning plots are available as [V2 accuracy](../results/dataset_v2/fine_tuned/accuracy_plot.png) and [V2 loss](../results/dataset_v2/fine_tuned/loss_plot.png). Frozen-head stage plots exist in the local experiment output directory but were not copied into the public-facing results tree.

## 8. Classification metrics

### 8.1 Original MobileNetV2 validation reports

#### Frozen-head best-validation-loss checkpoint

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.8769 | 0.9344 | 0.9048 | 61 |
| glass | 0.8205 | 0.8533 | 0.8366 | 75 |
| metal | 0.8154 | 0.8689 | 0.8413 | 61 |
| paper | 0.9231 | 0.8090 | 0.8623 | 89 |
| plastic | 0.7821 | 0.8472 | 0.8133 | 72 |
| trash | 0.7333 | 0.5238 | 0.6111 | 21 |
| **Macro average** | **0.8252** | **0.8061** | **0.8116** | **379** |
| **Weighted average** | **0.8407** | **0.8391** | **0.8374** | **379** |

Validation accuracy was 0.8391 and loss was 0.5140. See the [saved report](../results_mobilenetv2/validation_report.txt) and [confusion matrix](../results_mobilenetv2/validation_confusion_matrix.png).

#### Fine-tuned best-validation-loss checkpoint

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.9310 | 0.8852 | 0.9076 | 61 |
| glass | 0.8553 | 0.8667 | 0.8609 | 75 |
| metal | 0.7941 | 0.8852 | 0.8372 | 61 |
| paper | 0.9070 | 0.8764 | 0.8914 | 89 |
| plastic | 0.8406 | 0.8056 | 0.8227 | 72 |
| trash | 0.5455 | 0.5714 | 0.5581 | 21 |
| **Macro average** | **0.8122** | **0.8151** | **0.8130** | **379** |
| **Weighted average** | **0.8498** | **0.8470** | **0.8477** | **379** |

Validation accuracy was 0.8470 and loss was 0.5025. See the [saved report](../results/original_mobilenetv2/fine_tuned/validation_report.txt) and [confusion matrix](../results/original_mobilenetv2/fine_tuned/validation_confusion_matrix.png).

### 8.2 Dataset V2 validation report

The frozen-head stage's saved history records epoch-level loss and accuracy, but no separate frozen-head classification report or confusion matrix was found among the stage-one artifacts. Its measured best validation loss and accuracy at epoch 4 are reported in Section 7; per-class stage-one metrics are therefore not supplied.

The fine-tuned best-validation-loss checkpoint has the following saved report:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.8710 | 0.8852 | 0.8780 | 61 |
| glass | 0.8095 | 0.9067 | 0.8553 | 75 |
| metal | 0.7826 | 0.8852 | 0.8308 | 61 |
| paper | 0.8953 | 0.8652 | 0.8800 | 89 |
| plastic | 0.8689 | 0.7361 | 0.7970 | 72 |
| trash | 0.5882 | 0.4762 | 0.5263 | 21 |
| **Macro average** | **0.8026** | **0.7924** | **0.7946** | **379** |
| **Weighted average** | **0.8342** | **0.8338** | **0.8315** | **379** |

The saved report records validation accuracy 0.8338 and loss 0.4993. See the [V2 fine-tuned validation report](../results/dataset_v2/fine_tuned/validation_report.txt) and its [confusion matrix](../results/dataset_v2/fine_tuned/validation_confusion_matrix.png).

### 8.3 Original MobileNetV2 test report

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.9423 | 0.8167 | 0.8750 | 60 |
| glass | 0.8267 | 0.8158 | 0.8212 | 76 |
| metal | 0.7971 | 0.8871 | 0.8397 | 62 |
| paper | 0.8587 | 0.8876 | 0.8729 | 89 |
| plastic | 0.8732 | 0.8493 | 0.8611 | 73 |
| trash | 0.7143 | 0.7500 | 0.7317 | 20 |
| **Macro average** | **0.8354** | **0.8344** | **0.8336** | **380** |
| **Weighted average** | **0.8506** | **0.8474** | **0.8478** | **380** |

The saved fine-tuned test report records loss 0.5377, accuracy 0.8474, and 322 correct predictions out of 380. See the [original test report](../results/original_mobilenetv2/fine_tuned/test_report.txt), [test confusion matrix](../results/original_mobilenetv2/fine_tuned/test_confusion_matrix.png), and aggregate [confusion-matrix counts](../results/original_mobilenetv2/fine_tuned/test_confusion_matrix.csv).

### 8.4 Dataset V2 test report

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.8793 | 0.8500 | 0.8644 | 60 |
| glass | 0.8077 | 0.8289 | 0.8182 | 76 |
| metal | 0.7432 | 0.8871 | 0.8088 | 62 |
| paper | 0.8953 | 0.8652 | 0.8800 | 89 |
| plastic | 0.8923 | 0.7945 | 0.8406 | 73 |
| trash | 0.5789 | 0.5500 | 0.5641 | 20 |
| **Macro average** | **0.7995** | **0.7960** | **0.7960** | **380** |
| **Weighted average** | **0.8332** | **0.8289** | **0.8294** | **380** |

The saved evaluation records loss 0.465015, accuracy 0.828947 (82.8947%), 315 correct and 65 incorrect predictions. See the [V2 classification report](../results/dataset_v2/test_evaluation/classification_report.txt), [evaluation summary](../results/dataset_v2/test_evaluation/evaluation_summary.md), [confusion matrix image](../results/dataset_v2/test_evaluation/confusion_matrix.png), and [confusion-matrix CSV](../results/dataset_v2/test_evaluation/confusion_matrix.csv). The per-image prediction export is intentionally not linked in this report.

## 9. Evaluation results

### 9.1 Confusion matrices

Each matrix has true class as rows and predicted class as columns. Class order is `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

#### Original frozen-head validation, 379 images

| True \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 57 | 1 | 1 | 2 | 0 | 0 |
| glass | 0 | 64 | 3 | 0 | 8 | 0 |
| metal | 0 | 4 | 53 | 1 | 3 | 0 |
| paper | 4 | 1 | 5 | 72 | 4 | 3 |
| plastic | 1 | 7 | 1 | 1 | 61 | 1 |
| trash | 3 | 1 | 2 | 2 | 2 | 11 |

#### Original fine-tuned validation, 379 images

| True \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 54 | 0 | 2 | 4 | 0 | 1 |
| glass | 0 | 65 | 4 | 0 | 5 | 1 |
| metal | 0 | 3 | 54 | 1 | 2 | 1 |
| paper | 1 | 1 | 4 | 78 | 1 | 4 |
| plastic | 0 | 7 | 3 | 1 | 58 | 3 |
| trash | 3 | 0 | 1 | 2 | 3 | 12 |

#### Original MobileNetV2 test, 380 images

| True \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 49 | 0 | 0 | 9 | 0 | 2 |
| glass | 0 | 62 | 7 | 1 | 5 | 1 |
| metal | 0 | 5 | 55 | 1 | 1 | 0 |
| paper | 3 | 0 | 3 | 79 | 2 | 2 |
| plastic | 0 | 8 | 2 | 0 | 62 | 1 |
| trash | 0 | 0 | 2 | 2 | 1 | 15 |

#### Dataset V2 fine-tuned validation, 379 images

| True \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 54 | 0 | 1 | 5 | 0 | 1 |
| glass | 0 | 68 | 2 | 1 | 4 | 0 |
| metal | 0 | 4 | 54 | 1 | 1 | 1 |
| paper | 4 | 0 | 6 | 77 | 0 | 2 |
| plastic | 0 | 12 | 3 | 1 | 53 | 3 |
| trash | 4 | 0 | 3 | 1 | 3 | 10 |

#### Dataset V2 test, original test rows only, 380 images

| True \ Predicted | cardboard | glass | metal | paper | plastic | trash |
|---|---:|---:|---:|---:|---:|---:|
| cardboard | 51 | 0 | 0 | 6 | 0 | 3 |
| glass | 0 | 63 | 10 | 0 | 2 | 1 |
| metal | 1 | 4 | 55 | 0 | 2 | 0 |
| paper | 6 | 0 | 4 | 77 | 0 | 2 |
| plastic | 0 | 10 | 3 | 0 | 58 | 2 |
| trash | 0 | 1 | 2 | 3 | 3 | 11 |

The numerical matrices above were transcribed from saved text/CSV evaluation artifacts; linked PNG files are provided for visual inspection. Per-class support is small for Trash (20 test images, 21 validation images), so a change of only a few examples can noticeably move its reported rates.

### 9.2 Saved report and plot references

| Evidence | Artifact |
|---|---|
| Original frozen-head accuracy/loss curves | [Accuracy](../results_mobilenetv2/accuracy_plot.png) · [Loss](../results_mobilenetv2/loss_plot.png) |
| Original final fine-tuning curves | [Accuracy](../results/original_mobilenetv2/fine_tuned/accuracy.png) · [Loss](../results/original_mobilenetv2/fine_tuned/loss.png) |
| Original final validation matrix | [PNG](../results/original_mobilenetv2/fine_tuned/validation_confusion_matrix.png) |
| Original final test matrix | [PNG](../results/original_mobilenetv2/fine_tuned/test_confusion_matrix.png) · [CSV](../results/original_mobilenetv2/fine_tuned/test_confusion_matrix.csv) |
| Dataset V2 frozen-head curves | Saved in local-only stage-one outputs; not included in the public-facing results tree. |
| Dataset V2 fine-tuning curves | [Accuracy](../results/dataset_v2/fine_tuned/accuracy_plot.png) · [Loss](../results/dataset_v2/fine_tuned/loss_plot.png) |
| Dataset V2 final validation matrix | [PNG](../results/dataset_v2/fine_tuned/validation_confusion_matrix.png) |
| Dataset V2 test matrix | [PNG](../results/dataset_v2/test_evaluation/confusion_matrix.png) · [CSV](../results/dataset_v2/test_evaluation/confusion_matrix.csv) |

## 10. Original versus Dataset V2 comparison

| Fine-tuned model | Test split | Correct | Accuracy | Macro F1 | Weighted F1 | Test loss |
|---|---|---:|---:|---:|---:|---:|
| Original MobileNetV2 | Original 380-image test set | 322/380 | **84.74%** | 0.8336 | 0.8478 | 0.5377 |
| Dataset V2 MobileNetV2 | Same original 380-image test set | 315/380 | **82.8947%** | 0.7960 | 0.8294 | 0.465015 |

Dataset V2 was **1.85 percentage points lower in accuracy** on the same original test split. Although its recorded test loss is lower, accuracy and F1 are also lower; the available evidence does not justify describing Dataset V2 as an improvement. The two experiments preserve the test images, but they differ in training data composition and fitted weights. This is a descriptive comparison, not a causal estimate of what every kind of supplemental data would do.

Supplemental data should not be assumed to improve generalization automatically. In this experiment, the added candidates were concentrated in Cardboard and Plastic, added no Trash images, included provisional labels, and raised the max-to-min training class count ratio from 4.33 to 7.41. Those factors plausibly matter, but the experiment did not isolate their individual effects.

## 11. External RealWaste evaluation

### 11.1 Sample and aggregate result

The original fine-tuned model was evaluated on a separate sample of 120 RealWaste images, with 20 images in each mapped class. Saved external analysis reports 62 correct and 58 incorrect predictions, 51.67% accuracy, and macro F1 of 0.4980. Because all six class supports are equal, its weighted F1 is also 0.4980. This external evaluation was performed on the original model; no Dataset V2 external evaluation is recorded.

| External mapped class | Correct / 20 | Recall |
|---|---:|---:|
| cardboard | 11/20 | 55% |
| glass | 6/20 | 30% |
| metal | 14/20 | 70% |
| paper | 15/20 | 75% |
| plastic | 13/20 | 65% |
| trash | 3/20 | 15% |
| **Overall** | **62/120** | **51.67% accuracy** |

External macro precision was 54.39%, macro recall 51.67%, and macro/weighted F1 49.80%. See the saved [generalization report](../results/external_realwaste/generalization_report.md), [per-class comparison CSV](../results/external_realwaste/class_performance_comparison.csv), and [error analysis](../results_external_error_analysis/error_analysis.md).

### 11.2 Domain and taxonomy considerations

The saved visual analysis describes the selected RealWaste sample as images captured at landfill reception, often showing textured ground, dirt, debris, damaged or partial items, and more surrounding scene context. The selected local examples more often show isolated items against plain backgrounds. The audit also recorded a difference in source geometry: the original images are 512 × 384 (4:3), while the selected RealWaste images are 524 × 524 (1:1); direct resizing to 256 × 192 changes their geometry differently. These are documented dataset/source differences and plausible contributors to domain shift, not proof that any one factor caused the accuracy gap.

The external source's `Miscellaneous Trash` category was mapped to WasteWise `trash`. That mapping is not proof of semantic equivalence. The model has six closed-set outputs and no reject option for mixed, unfamiliar, or ambiguous examples. The largest saved confusion was 9 of 20 external Trash images predicted as Metal; Glass recall was also low at 30%.

The 51.67% score is limited evidence: the sample is small, class-balanced by construction, and cannot estimate real deployment prevalence or performance across all waste streams, locations, cameras, or operating conditions. The original local test accuracy is 33.07 percentage points higher, but that is a different source distribution and a retrospectively reused test split. Neither number should be presented as universal real-world accuracy.

## 12. Critical analysis

### 12.1 Class imbalance and Trash coverage

Trash is the smallest original class with 137 images (96 in training). It remains the smallest Dataset V2 training class at 96 because the supplemental dataset contributes no Trash samples. The original model's test Trash F1 was 0.7317; the V2 value was 0.5641, each based on 20 test images. V2 class weighting raises the Trash training weight to approximately 4.5816, but weighting changes loss contribution rather than adding new appearances, environments, or subtypes. It cannot resolve an ambiguous class definition or replace data diversity.

### 12.2 Transfer learning

ImageNet-pretrained MobileNetV2 supplies a reusable feature extractor, allowing the classifier to begin from learned visual filters rather than learning all representations from the comparatively small local dataset. The frozen-head stage reduces the number of trainable weights initially; low-rate fine-tuning then adapts selected late feature layers. This is a sound data-efficient design choice for the project scale, but transfer learning does not guarantee robust performance under a different capture domain or taxonomy.

### 12.3 Overfitting indicators

Both original and V2 histories show training loss decreasing and training accuracy increasing. In the original fine-tuning history, training accuracy reaches 0.9819 and training loss 0.0631 by epoch 9, while validation loss rises from its minimum 0.5025 at epoch 4 to 0.5443 at epoch 9. In V2 fine-tuning, training accuracy reaches 0.9303 by epoch 7, while validation loss reaches its minimum at epoch 2 and later increases to 0.5658. These trends are consistent with overfitting risk.

They are not proof of a single mechanism: training and validation have different augmentation behavior, class weighting affects training loss, small validation supports are noisy, and checkpoint selection uses validation loss rather than the maximum validation accuracy. The external result further shows that good in-distribution performance does not ensure target-domain performance.

### 12.4 Data quality, duplication, and leakage

The supplemental source's filename/folder conflicts prompted a 105-image quarantine; they were not relabeled by filename. The other accepted source-folder labels remained provisional. Eleven exact duplicate entries were removed within the supplemental candidate set; two exact duplicates of the original dataset were excluded earlier. Twenty-eight perceptual comparisons were manually judged distinct. These controls reduce known duplicate contamination, but do not validate semantic labels or guarantee absence of all near-duplicates.

Keeping all supplemental rows in Training and preserving the original validation and test rows avoids contaminating those held-out partitions with new training examples and makes the result comparable on the same local test images. Still, repeated evaluation on one test set across historical CNN experiments and later comparisons creates selection bias risk: the observed test metrics are retrospective and likely less independent than a one-time untouched evaluation.

### 12.5 In-distribution versus external generalization

The local test evaluates images from the same source collection and split process used for development. The external RealWaste sample changes background, capture environment, aspect ratio, object condition, and potentially category semantics. The 84.74% local score and 51.67% external score answer different questions. Their gap supports a domain-generalization concern, but the small external sample and taxonomy ambiguity prevent causal attribution or broad population claims.

## 13. Limitations and future work

### Limitations

- The original dataset is modest in size and imbalanced, particularly for Trash.
- Dataset V2 supplemental labels are provisional; 105 suspicious filename/folder conflicts were quarantined, but other folder-based labels were not all visually validated.
- The supplemental archive has 989 images rather than the 1,000 stated by its source documentation.
- Dataset-level CC BY 4.0 does not independently establish each image's rights, photographer attribution, privacy/publicity status, or model/property releases.
- The original test split has informed earlier comparisons and must be treated as retrospective.
- The external evaluation uses only 120 images, 20 per mapped class, and has potential label-definition mismatch.
- The closed-set classifier cannot abstain on uncertain, mixed, or out-of-scope material.
- A lower test loss for V2 coexists with lower test accuracy and F1; metric conclusions depend on the evaluation measure and should be reported together.

### Proposed future work (not performed in this report)

1. Resolve supplemental label and image-rights questions before any redistribution or renewed integration.
2. Acquire more rights-cleared, label-reviewed images, prioritizing Trash and Glass and covering diverse disposal settings, backgrounds, object damage, scales, lighting, and cameras.
3. Define a consistent taxonomy for residual, mixed, organic, and ambiguous materials; consider an explicit reject/uncertain option if requirements support it.
4. Establish a new untouched, grouped evaluation design by location or collection session, with a separate target-domain validation set and a larger independent test sample.
5. Run controlled experiments that vary one factor at a time (data source, augmentation, class balancing, or preprocessing) and report per-class metrics and uncertainty.
6. Assess calibration and operational failure modes; high confidence should not be assumed to imply correctness.

These are recommendations only, not results from additional experiments.

## 14. Data attribution and licensing

The supplemental Recyclable Waste Image Dataset v1 is attributed in the project audit to Joao Alves, Mendeley Data, DOI [10.17632/h5pxbsdz4m.1](https://doi.org/10.17632/h5pxbsdz4m.1), with a dataset-level CC BY 4.0 declaration. Attribution and a description of changes are required when applicable. The project audit notes that per-image rights and photographer notices were not supplied or independently verified; therefore, this report does not claim that every image is cleared for redistribution.

The original dataset's definitive publisher and licensing status are not established in the inspected project artifacts. The external RealWaste sample is attributed in the local record to the RealWaste dataset, cited to Single, Iranmanesh, and Raad (2023), UCI Machine Learning Repository, DOI [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G), with a recorded CC BY 4.0 license. Its limited evaluation use does not make the images part of the training data.

No repository-wide software license is asserted in this report. Dataset and model terms must be considered separately from code reuse rights. Full attribution and caveats are documented in [`docs/data_and_licensing.md`](data_and_licensing.md).

## 15. Conclusion

The project established a reproducible six-class image pipeline, explored custom CNNs, and completed an ImageNet MobileNetV2 transfer-learning workflow with frozen-head training and selective fine-tuning. The original model achieved 84.74% test accuracy on the 380-image original test split. Dataset V2, which added 871 supplemental training candidates while preserving validation and test, achieved 82.8947% (315/380) on the same split and therefore did not improve measured test accuracy.

The external 120-image RealWaste sample produced 51.67% accuracy and macro F1 0.4980 for the original model. This is evidence that local performance does not transfer directly to the sampled external conditions, not a universal deployment estimate. Class imbalance, low Trash coverage, provisional supplemental labels, unresolved per-image rights, repeated use of the local test split, and external sample size all constrain conclusions. The most defensible next step is not to assume more images will help, but to improve rights and label review, acquire representative domain-matched examples, and evaluate future changes with a new independent test design.
