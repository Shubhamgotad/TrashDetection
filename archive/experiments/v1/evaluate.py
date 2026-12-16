"""Evaluate the saved waste classifier on the held-out testing dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow_data_pipeline import CLASS_TO_INDEX, build_datasets


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "best_model.keras"
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_INDICES = tuple(range(len(CLASS_NAMES)))


def collect_true_labels(test_dataset: tf.data.Dataset) -> np.ndarray:
    """Collect integer labels from batches in the testing dataset."""
    label_batches = [labels.numpy() for _, labels in test_dataset]
    if not label_batches:
        raise ValueError("The testing dataset contains no labels.")
    return np.concatenate(label_batches)


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save a labeled heatmap of the true and predicted class counts."""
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
        title="Waste Classification Confusion Matrix",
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


def evaluate_saved_model(
    model_path: Path = MODEL_PATH,
    results_dir: Path = RESULTS_DIR,
) -> tuple[np.ndarray, str]:
    """Load the saved model and report its performance on test data only."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    if tuple(CLASS_TO_INDEX.get(name) for name in CLASS_NAMES) != CLASS_INDICES:
        raise ValueError("CLASS_NAMES order does not match the class-to-index mapping.")

    model = tf.keras.models.load_model(model_path)
    datasets, _ = build_datasets()
    if "Testing" not in datasets:
        raise ValueError("The data pipeline did not provide a Testing dataset.")
    test_dataset = datasets["Testing"]

    # Predictions and labels come from the same unshuffled testing dataset.
    probabilities = model.predict(test_dataset, verbose=1)
    predicted_labels = np.argmax(probabilities, axis=1)
    true_labels = collect_true_labels(test_dataset)

    if len(true_labels) != len(predicted_labels):
        raise ValueError(
            "The number of testing labels does not match the number of predictions."
        )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
    )
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=CLASS_INDICES,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
    )

    report_path = results_dir / "classification_report.txt"
    with report_path.open("w", encoding="utf-8") as report_file:
        report_file.write(report)

    matrix_path = results_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(matrix, CLASS_NAMES, matrix_path)

    print("Classification report:")
    print(report)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(f"\nClassification report saved to: {report_path}")
    print(f"Confusion matrix image saved to: {matrix_path}")

    return matrix, report


def main() -> None:
    evaluate_saved_model()


if __name__ == "__main__":
    main()
