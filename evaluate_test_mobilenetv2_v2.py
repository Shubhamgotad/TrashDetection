"""Evaluate the saved Dataset V2 checkpoint on its original test split only."""

import csv
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow_data_pipeline import (
    BATCH_SIZE,
    CLASS_TO_INDEX,
    decode_resize_normalize,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "dataset_v2" / "combined_split_manifest.csv"
ORIGINAL_MANIFEST_PATH = PROJECT_ROOT / "data_split_manifest.csv"
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results_mobilenetv2_v2"
    / "finetuned"
    / "best_model.keras"
)
RESULTS_DIR = PROJECT_ROOT / "results_mobilenetv2_v2" / "test_evaluation"
EXPECTED_TEST_COUNT = 380
ORIGINAL_TEST_ACCURACY = 0.8474
ORIGINAL_SOURCE = "WasteWise original dataset"
CLASS_NAMES = tuple(
    name for name, _ in sorted(CLASS_TO_INDEX.items(), key=lambda item: item[1])
)
CLASS_INDICES = tuple(CLASS_TO_INDEX[name] for name in CLASS_NAMES)


def load_test_rows(
    manifest_path: Path = MANIFEST_PATH,
    original_manifest_path: Path = ORIGINAL_MANIFEST_PATH,
) -> list[dict[str, str]]:
    """Load and validate only test rows from the V2 and original manifests."""
    for path in (manifest_path, original_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest not found: {path}")

    required_v2_columns = {
        "image_path",
        "class_name",
        "class_index",
        "split",
        "source_dataset",
        "label_status",
    }
    test_rows: list[dict[str, str]] = []
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required_v2_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError("Dataset V2 manifest has an unexpected schema.")

        seen_paths: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if row["split"] != "Testing":
                continue
            class_name = row["class_name"].strip().lower()
            if class_name not in CLASS_TO_INDEX:
                raise ValueError(
                    f"Unknown test class {class_name!r} in V2 row {row_number}."
                )
            try:
                class_index = int(row["class_index"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid class index in V2 test row {row_number}."
                ) from error
            if class_index != CLASS_TO_INDEX[class_name]:
                raise ValueError(
                    f"Class/index mismatch in V2 test row {row_number}: "
                    f"{class_name}={class_index}."
                )
            if row["source_dataset"] != ORIGINAL_SOURCE:
                raise ValueError(
                    "The test split must contain only original WasteWise images; "
                    f"found source {row['source_dataset']!r}."
                )
            if not row["image_path"]:
                raise ValueError(f"Missing test path in V2 row {row_number}.")
            if row["image_path"] in seen_paths:
                raise ValueError(
                    f"Duplicate test path in Dataset V2 manifest: {row['image_path']}"
                )
            seen_paths.add(row["image_path"])
            image_path = (PROJECT_ROOT / Path(row["image_path"])).resolve()
            try:
                image_path.relative_to(PROJECT_ROOT.resolve())
            except ValueError as error:
                raise ValueError(
                    f"Test path escapes the project root: {row['image_path']}"
                ) from error
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Test image from V2 row {row_number} was not found: {image_path}"
                )
            row["_resolved_path"] = str(image_path)
            test_rows.append(row)

    if len(test_rows) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_TEST_COUNT} V2 test images; "
            f"found {len(test_rows)}."
        )

    required_original_columns = {"split", "image_path", "label"}
    original_test_rows: list[tuple[str, str]] = []
    with original_manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required_original_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError("Original split manifest has an unexpected schema.")
        for row in reader:
            if row["split"] == "Testing":
                original_test_rows.append(
                    (row["image_path"], row["label"].strip().lower())
                )

    v2_test_rows = [
        (row["image_path"], row["class_name"].strip().lower()) for row in test_rows
    ]
    if v2_test_rows != original_test_rows:
        raise ValueError(
            "Dataset V2 test rows do not exactly match the original test paths "
            "and labels."
        )
    return test_rows


def build_test_dataset(
    test_rows: list[dict[str, str]],
) -> tf.data.Dataset:
    """Build a non-shuffled dataset exclusively from validated test rows."""
    paths = [row["_resolved_path"] for row in test_rows]
    labels = [int(row["class_index"]) for row in test_rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        decode_resize_normalize,
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def save_confusion_matrix_plot(matrix: np.ndarray, output_path: Path) -> None:
    """Save a labeled confusion-matrix image."""
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of images")
    positions = np.arange(len(CLASS_NAMES))
    axis.set(
        xticks=positions,
        yticks=positions,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Dataset V2 Original Test Split Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row_index, column_index] > threshold
                    else "black"
                ),
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate_dataset_v2_test() -> dict[str, float | int]:
    """Evaluate the specified saved checkpoint once on the original test split."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Dataset V2 checkpoint not found: {CHECKPOINT_PATH}")
    if RESULTS_DIR.exists():
        raise FileExistsError(
            f"Test-evaluation output already exists; refusing to overwrite: "
            f"{RESULTS_DIR}"
        )

    test_rows = load_test_rows()
    test_dataset = build_test_dataset(test_rows)
    class_distribution = {
        name: sum(row["class_name"].strip().lower() == name for row in test_rows)
        for name in CLASS_NAMES
    }
    if sum(class_distribution.values()) != EXPECTED_TEST_COUNT:
        raise ValueError("Test class distribution does not sum to 380.")

    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Test images: {len(test_rows)}")
    print("Original test split class distribution:")
    for name in CLASS_NAMES:
        print(f"  {name}: {class_distribution[name]}")
    print("\nEvaluating the saved best checkpoint on the original test split only.")

    model = tf.keras.models.load_model(CHECKPOINT_PATH)
    if model.output_shape[-1] != len(CLASS_TO_INDEX):
        raise ValueError(
            f"Checkpoint output has {model.output_shape[-1]} classes; "
            f"expected {len(CLASS_TO_INDEX)}."
        )

    metrics = model.evaluate(test_dataset, return_dict=True, verbose=1)
    probabilities = model.predict(test_dataset, verbose=1)
    if probabilities.shape != (EXPECTED_TEST_COUNT, len(CLASS_TO_INDEX)):
        raise ValueError(
            f"Unexpected prediction shape: {probabilities.shape}; expected "
            f"({EXPECTED_TEST_COUNT}, {len(CLASS_TO_INDEX)})."
        )
    true_labels = np.asarray([int(row["class_index"]) for row in test_rows])
    predicted_labels = np.argmax(probabilities, axis=1)
    if len(true_labels) != len(predicted_labels):
        raise ValueError("Test labels and predictions have different lengths.")

    correct_count = int(np.sum(true_labels == predicted_labels))
    incorrect_count = EXPECTED_TEST_COUNT - correct_count
    test_loss = float(metrics["loss"])
    test_accuracy = float(metrics["accuracy"])
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
    )
    report_metrics = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
        output_dict=True,
    )
    report_text = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
    )

    RESULT_FILES = (
        "classification_report.txt",
        "confusion_matrix.csv",
        "confusion_matrix.png",
        "predictions.csv",
        "evaluation_summary.md",
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=False)

    report_path = RESULTS_DIR / RESULT_FILES[0]
    report_path.write_text(
        f"Checkpoint: {CHECKPOINT_PATH}\n"
        f"Manifest: {MANIFEST_PATH}\n"
        f"Evaluation date: {date.today().isoformat()}\n"
        f"Test images: {EXPECTED_TEST_COUNT}\n"
        f"Test loss: {test_loss:.6f}\n"
        f"Test accuracy: {test_accuracy:.6f}\n"
        f"Correct predictions: {correct_count}\n"
        f"Incorrect predictions: {incorrect_count}\n"
        f"Macro precision: {report_metrics['macro avg']['precision']:.6f}\n"
        f"Macro recall: {report_metrics['macro avg']['recall']:.6f}\n"
        f"Macro F1-score: {report_metrics['macro avg']['f1-score']:.6f}\n"
        f"Weighted precision: {report_metrics['weighted avg']['precision']:.6f}\n"
        f"Weighted recall: {report_metrics['weighted avg']['recall']:.6f}\n"
        f"Weighted F1-score: {report_metrics['weighted avg']['f1-score']:.6f}\n\n"
        f"{report_text}\n",
        encoding="utf-8",
    )

    matrix_path = RESULTS_DIR / "confusion_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label/predicted_label", *CLASS_NAMES])
        for class_name, row_values in zip(CLASS_NAMES, matrix.tolist()):
            writer.writerow([class_name, *row_values])
    save_confusion_matrix_plot(matrix, RESULTS_DIR / "confusion_matrix.png")

    prediction_path = RESULTS_DIR / "predictions.csv"
    prediction_fields = [
        "image_path",
        "true_class",
        "true_class_index",
        "predicted_class",
        "predicted_class_index",
        "correct",
        "confidence",
    ]
    prediction_fields.extend(f"probability_{name}" for name in CLASS_NAMES)
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=prediction_fields)
        writer.writeheader()
        for row, true_index, predicted_index, probability_row in zip(
            test_rows, true_labels, predicted_labels, probabilities
        ):
            record: dict[str, str | int | bool | float] = {
                "image_path": row["image_path"],
                "true_class": CLASS_NAMES[int(true_index)],
                "true_class_index": int(true_index),
                "predicted_class": CLASS_NAMES[int(predicted_index)],
                "predicted_class_index": int(predicted_index),
                "correct": bool(true_index == predicted_index),
                "confidence": float(np.max(probability_row)),
            }
            record.update(
                {
                    f"probability_{name}": float(probability_row[index])
                    for index, name in enumerate(CLASS_NAMES)
                }
            )
            writer.writerow(record)

    baseline_difference = test_accuracy - ORIGINAL_TEST_ACCURACY
    distribution_lines = "\n".join(
        f"| {name} | {CLASS_TO_INDEX[name]} | {class_distribution[name]} |"
        for name in CLASS_NAMES
    )
    summary = f"""# Dataset V2 original test split evaluation

- Evaluation date: {date.today().isoformat()}
- Checkpoint: `{CHECKPOINT_PATH}`
- Dataset V2 manifest: `{MANIFEST_PATH}`
- Test images evaluated: **{EXPECTED_TEST_COUNT}**
- Split provenance: original WasteWise Testing rows only; verified against `data_split_manifest.csv`
- Correct predictions: **{correct_count}**
- Incorrect predictions: **{incorrect_count}**
- Test loss: **{test_loss:.6f}**
- Test accuracy: **{test_accuracy:.6%}**

## Test split class distribution

| Class | Index | Images |
|---|---:|---:|
{distribution_lines}

## Per-class metrics

{report_text}

## Comparison with original MobileNetV2 baseline

Original baseline test accuracy: **{ORIGINAL_TEST_ACCURACY:.2%}** on the original 380-image test split.

Dataset V2 fine-tuned MobileNetV2 test accuracy: **{test_accuracy:.2%}** on the same original 380-image test split.

Difference: **{baseline_difference * 100:+.2f} percentage points**. This is a descriptive comparison only; the original test split was not used for training, model selection, or hyperparameter tuning.

## Confusion matrix

Rows are true labels; columns are predicted labels. See `confusion_matrix.csv` and `confusion_matrix.png`.

```text
{matrix}
```

## Artifacts

- `classification_report.txt`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `predictions.csv`
- `evaluation_summary.md`

No training, fine-tuning, threshold tuning, or additional experiment was performed by this evaluation script.
"""
    (RESULTS_DIR / RESULT_FILES[4]).write_text(summary, encoding="utf-8")

    print("\nDataset V2 original test split results:")
    print(f"  Test loss: {test_loss:.6f}")
    print(f"  Test accuracy: {test_accuracy:.6%}")
    print(f"  Correct: {correct_count}")
    print(f"  Incorrect: {incorrect_count}")
    print("\nPer-class, macro, and weighted metrics:")
    print(report_text)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(
        f"\nOriginal MobileNetV2 accuracy on the original test split: "
        f"{ORIGINAL_TEST_ACCURACY:.2%}"
    )
    print(
        f"Dataset V2 accuracy on the same original test split: "
        f"{test_accuracy:.2%} "
        f"({baseline_difference * 100:+.2f} percentage points)"
    )
    print(f"Evaluation artifacts: {RESULTS_DIR}")

    return {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
    }


def main() -> None:
    evaluate_dataset_v2_test()


if __name__ == "__main__":
    main()
