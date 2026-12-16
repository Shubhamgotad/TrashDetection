"""Evaluate the fine-tuned MobileNetV2 model on validation data only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow_data_pipeline import CLASS_TO_INDEX, build_datasets


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results_mobilenetv2_finetuned"
MODEL_PATH = RESULTS_DIR / "best_model.keras"
CLASS_NAMES = tuple(
    class_name
    for class_name, _ in sorted(CLASS_TO_INDEX.items(), key=lambda item: item[1])
)
CLASS_INDICES = tuple(CLASS_TO_INDEX[name] for name in CLASS_NAMES)


def collect_true_labels(validation_dataset: tf.data.Dataset) -> np.ndarray:
    """Collect integer labels from batches in the validation dataset."""
    label_batches = [labels.numpy() for _, labels in validation_dataset]
    if not label_batches:
        raise ValueError("The validation dataset contains no labels.")
    return np.concatenate(label_batches)


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save a labeled heatmap of validation class counts."""
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of images")

    tick_positions = np.arange(len(class_names))
    axis.set(
        xticks=tick_positions,
        yticks=tick_positions,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Fine-Tuned MobileNetV2 Validation Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate_finetuned_mobilenetv2(
    model_path: Path = MODEL_PATH,
    results_dir: Path = RESULTS_DIR,
) -> tuple[np.ndarray, str, dict[str, float]]:
    """Evaluate the fine-tuned model using only the validation dataset."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Fine-tuned model not found: {model_path}")
    if not results_dir.is_dir():
        raise FileNotFoundError(
            f"Fine-tuned results directory not found: {results_dir}"
        )

    model = tf.keras.models.load_model(model_path)
    datasets, _ = build_datasets()
    if "Validation" not in datasets:
        raise ValueError("The data pipeline did not provide a Validation dataset.")
    validation_dataset = datasets["Validation"]

    validation_metrics = model.evaluate(
        validation_dataset,
        return_dict=True,
        verbose=1,
    )
    validation_loss = float(validation_metrics["loss"])
    validation_accuracy = float(validation_metrics["accuracy"])

    # The validation dataset is unshuffled, so prediction and label order matches.
    probabilities = model.predict(validation_dataset, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)
    true_labels = collect_true_labels(validation_dataset)

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "The number of validation labels does not match the number of predictions."
        )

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
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
    )
    macro_f1 = float(report_metrics["macro avg"]["f1-score"])
    weighted_f1 = float(report_metrics["weighted avg"]["f1-score"])

    report_path = results_dir / "validation_report.txt"
    with report_path.open("w", encoding="utf-8") as report_file:
        report_file.write(f"Validation loss: {validation_loss:.4f}\n")
        report_file.write(f"Validation accuracy: {validation_accuracy:.4f}\n")
        report_file.write(f"Macro average F1-score: {macro_f1:.4f}\n")
        report_file.write(f"Weighted average F1-score: {weighted_f1:.4f}\n\n")
        report_file.write(report)
        report_file.write("\nConfusion matrix (rows=true, columns=predicted):\n")
        report_file.write(json.dumps(matrix.tolist(), indent=2))
        report_file.write("\n")

    matrix_path = results_dir / "validation_confusion_matrix.png"
    save_confusion_matrix_plot(matrix, CLASS_NAMES, matrix_path)

    print(f"Fine-tuned MobileNetV2 validation loss: {validation_loss:.4f}")
    print(f"Fine-tuned MobileNetV2 validation accuracy: {validation_accuracy:.4f}")
    print("\nFine-tuned MobileNetV2 validation classification report:")
    print(report)
    print(f"Macro average F1-score: {macro_f1:.4f}")
    print(f"Weighted average F1-score: {weighted_f1:.4f}")
    print("Validation confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(f"\nValidation report saved to: {report_path}")
    print(f"Confusion matrix image saved to: {matrix_path}")

    return matrix, report, {
        "loss": validation_loss,
        "accuracy": validation_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def main() -> None:
    evaluate_finetuned_mobilenetv2()


if __name__ == "__main__":
    main()
