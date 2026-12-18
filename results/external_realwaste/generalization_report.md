# WasteWise MobileNetV2 Generalization Analysis

## Executive summary

The fine-tuned model performs consistently on the project’s local validation and test splits (84.70% and 84.74% accuracy), but substantially worse on the external RealWaste sample (51.67%). Its external macro F1 is 0.4980 versus 0.8336 on the local test set. This gap is the strongest evidence of limited cross-domain generalization. The RealWaste sample contains 20 images per class, so it is balanced by design and should not be read as a deployment-prevalence estimate.

Trash is the most concerning class: local test recall is 75% (15/20), compared with 15% (3/20) externally. The external errors are not simply low-confidence indecision: 9 of 20 RealWaste Miscellaneous Trash images were predicted as metal, and several errors across classes have high top-class scores. The earlier aspect-preserving padding experiment did not improve aggregate performance: accuracy fell from 51.67% to 49.17%, although Paper and Trash recall improved on this small sample.

The evidence supports both a domain-shift concern and an overfitting indicator, but does not prove that overfitting alone caused the external gap. The local test score is retrospective: project documentation says the test set was used in earlier model comparisons. The RealWaste files have no exact SHA-256 matches against local images, but perceptual duplicates and target-label equivalence were not audited independently.

## Aggregate performance

| Evaluation | N | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1 selected validation checkpoint | 379 | 83.91% | 82.52% | 80.61% | 81.16% | 83.74% | Minimum validation loss at epoch 5 |
| Fine-tuned selected validation checkpoint | 379 | 84.70% | 81.22% | 81.51% | 81.30% | 84.77% | Minimum validation loss at epoch 4 |
| Fine-tuned original test | 380 | 84.74% | 83.54% | 83.44% | 83.36% | 84.78% | Test set previously used during model comparisons |
| RealWaste external, production preprocessing (A) | 120 | 51.67% | 54.39% | 51.67% | 49.80% | 49.80% | 20/class; 0 API failures |
| RealWaste external, aspect-preserving pad (B) | 120 | 49.17% | 50.29% | 49.17% | 47.61% | 47.61% | Same model and images; padding A/B experiment |

Macro and weighted values differ on the local sets because class supports differ. The external sample has equal support per class, so its macro and weighted F1 coincide. Training-history values below are epoch metrics, not a separately generated clean training-set evaluation report.

## Training curves and overfitting indicators

| Training stage | Selected epoch (minimum val loss) | Train accuracy at selected epoch | Validation accuracy at selected epoch | Gap | Train loss | Validation loss |
|---|---:|---:|---:|---:|---:|---:|
| Frozen-backbone head training | 5 of 10 | 91.23% | 83.91% | 7.33 pp | 0.2609 | 0.5140 |
| Fine-tuning | 4 of 9 | 96.44% | 84.70% | 11.74 pp | 0.0983 | 0.5025 |

By the final recorded epochs, training accuracy rises to 96.21% (Stage 1) and 98.19% (fine-tuning), while final validation accuracy is 81.79% and 86.28%, respectively. Fine-tuning validation loss reaches its minimum at epoch 4, then ends at 0.5443 while training loss keeps falling to 0.0631. This train/validation separation and the later validation-loss rise are **overfitting indicators**. They are not definitive proof: training metrics are measured during augmented training batches, validation is unaugmented, and best checkpoints are selected by validation loss. The production checkpoint is the fine-tuned best-validation-loss checkpoint, not the last training epoch.

There is a much larger external shift than the local train/validation gap: local test accuracy is 84.74%, but RealWaste accuracy is 51.67% (33.07 percentage points lower). The local split performance alone therefore does not characterize target-domain performance.

## Class-wise performance

Full per-class precision, recall, F1, support, and accuracy across all reportable evaluations are in [class_performance_comparison.csv](class_performance_comparison.csv). The available reports do not contain training-split class-wise precision/recall/F1; training results are only aggregate history. Those values are intentionally not imputed.

### Trash

| Evaluation | Precision | Recall / accuracy | F1 | Correct / support |
|---|---:|---:|---:|---:|
| Stage 1 validation | 73.33% | 52.38% | 61.11% | 11/21 |
| Fine-tuned validation | 54.55% | 57.14% | 55.81% | 12/21 |
| Local original test | 71.43% | 75.00% | 73.17% | 15/20 |
| RealWaste external A | 23.08% | 15.00% | 18.18% | 3/20 |
| RealWaste padded B | 25.00% | 20.00% | 22.22% | 4/20 |

Local validation Trash recall is already below the other classes after fine-tuning, while the local test result is better on only 20 examples. The external result collapses to 3/20 correct. In the external confusion matrix, Trash maps to Metal 9 times, Cardboard 4, Plastic 3, and Paper 1. Padding changes Trash from 3/20 to 4/20, but also degrades overall accuracy and macro F1. This one-example increase is not evidence that padding resolves the Trash problem.

The local source has 137 Trash images (5.4% of 2,527), including 96 in the training split. The fine-tuning code applies class weights calculated from training labels; Trash’s weight is about 3.07, versus 0.71-1.04 for other classes. Weighting changes the loss contribution, but cannot create missing examples, new backgrounds, or more varied Trash subtypes.

### Other external weak points

- **Glass:** recall falls from 81.58% on local test to 30.00% externally, while external precision remains 85.71%. This pattern is consistent with the model rarely choosing Glass for external examples, rather than many non-Glass images being called Glass. External Glass is confused with Metal (5), Paper (4), and Plastic (4).
- **Cardboard:** external recall is 55.00%, with 7/20 predicted as Paper. This is consistent with a narrow material-boundary problem; the available sample cannot distinguish visual ambiguity from a label mismatch.
- **Metal:** external recall is 70.00%, but precision is only 43.75%, reflecting false positives, especially Trash->Metal and Glass->Metal.
- **Paper:** it is strongest externally at 75% accuracy and 0.625 F1. Padding raises external Paper recall to 85%, but does not offset losses in other classes.

## Class imbalance and visual diversity

The source dataset has 2,527 images. Reported class counts are Cardboard 403, Glass 501, Metal 410, Paper 594, Plastic 482, and Trash 137. The largest class is 4.34 times the smallest. The stratified 70/15/15 manifest contains 1,768 training, 379 validation, and 380 test images:

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| cardboard | 282 | 61 | 60 | 403 |
| glass | 350 | 75 | 76 | 501 |
| metal | 287 | 61 | 62 | 410 |
| paper | 416 | 89 | 89 | 594 |
| plastic | 337 | 72 | 73 | 482 |
| trash | 96 | 21 | 20 | 137 |

The split is class-stratified, so the local results represent the same-source distribution; they do not address whether each class covers the target deployment’s visual diversity. The `trash` category is both the smallest and semantically broad. External RealWaste uses `Miscellaneous Trash`, mapped to local `trash`; equivalence of these definitions has not been independently reviewed.

The contact sheet in the preceding error analysis compares three local held-out examples with three representative external errors per class. **Observed in these selected examples:** local images are often isolated objects against smooth, plain indoor-looking backgrounds; RealWaste images are often on textured gray/blue receiving-ground surfaces and can show dirt, damage, fragments, mixed items, or more surrounding context. This is qualitative evidence from selected examples, not a full-image dataset audit.

All 2,527 local images are 512x384 (4:3); all 120 selected RealWaste images are 524x524 (1:1). The production/training path directly resizes both to 256x192. Local geometry is preserved by that target shape, while square external images are stretched horizontally. The controlled A/B experiment tested aspect-preserving resize plus neutral padding on the same square external sample, but B decreased accuracy by 2.50 points and macro F1 by 2.19 points. This does not rule out a geometry effect; it shows that this padding intervention was not a net improvement and that background/domain differences remain untested.

## Augmentation and representation

The model graph applies `RandomFlip("horizontal")`, `RandomRotation(0.1)`, and `RandomZoom(0.1)` before input rescaling. These provide left/right reflection and modest geometric perturbations. The graph has dropout in the classification head (0.3 and 0.2); fine-tuning unfreezes eligible layers among the final 30 MobileNetV2 layers and keeps BatchNormalization frozen. Training and validation use the same RGB conversion and direct 192x256 resize; MobileNetV2 input rescaling is embedded in the model.

The inspected strategy does not include explicit brightness/contrast/color variation, shadow variation, background replacement/clutter, occlusion, or dirty/crushed/mixed-material augmentation. This is an absence in the inspected training code, not proof that every listed shift exists in the full source dataset. The prior visual comparison gives evidence for background and object-condition shifts; the existing dataset does not have a recorded per-image attribute audit for lighting, orientation, or object scale.

## Evidence versus hypotheses

**Observed evidence:** local test and validation metrics are close overall; training history has a widening train/validation gap; Trash is 5.4% of the local source and has only 96 training examples; external performance is much lower, especially for Trash and Glass; images differ in source, size/aspect ratio, and selected visual examples; padding A/B reduces aggregate external metrics.

**Plausible hypotheses, not established causes:** the mixed/residual meaning of RealWaste `Miscellaneous Trash`, insufficient target-domain background/condition diversity, and the 4:3-to-square geometric distortion may each contribute. The current evidence does not quantify their individual causal effects. No label audit, full dataset visual attribute annotation, or test on a larger untouched deployment sample was performed.

## Recommended next training experiment

Use a **label-reviewed, domain-matched training addition while preserving the current RealWaste 120 as a locked evaluation set**. First agree on the Trash crosswalk (recyclable material vs mixed/contaminated/unknown), then collect a class-balanced sample with explicit variation in backgrounds, lighting, orientation, object scale, and damaged/dirty states. Split the new samples by collection session/location to limit near-duplicate leakage. Compare the current training recipe against one expanded-data run using the same architecture, input path, optimizer schedule, and validation design. Keep the 120-image set out of fitting and model selection; add a separate target-domain validation set for decisions. This directly tests the strongest supported issue (source and class coverage) without assuming padding is the solution.

See [recommendations.md](recommendations.md) for a ranked action list, estimated benefit/cost, and guardrails. No retraining or model changes were performed for this analysis.