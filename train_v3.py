"""Train and evaluate the class-weighted Version 3 waste classifier."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from cnn_model_v2 import build_cnn_model_v2
from tensorflow_data_pipeline import CLASS_TO_INDEX, build_datasets


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results_v3"
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 4


def collect_training_labels(training_dataset: tf.data.Dataset) -> np.ndarray:
    """Collect integer labels from all batches in the training dataset."""
    label_batches = [labels.numpy() for _, labels in training_dataset]
    if not label_batches:
        raise ValueError("The training dataset contains no labels.")
    return np.concatenate(label_batches)


def calculate_class_weights(training_labels: np.ndarray) -> np.ndarray:
    """Calculate balanced weights indexed by the project's class IDs."""
    num_classes = len(CLASS_TO_INDEX)
    expected_indices = list(range(num_classes))
    if sorted(CLASS_TO_INDEX.values()) != expected_indices:
        raise ValueError("CLASS_TO_INDEX values must be contiguous integers starting at 0.")
    if training_labels.ndim != 1 or training_labels.size == 0:
        raise ValueError("Training labels must be a non-empty one-dimensional array.")
    if np.any(training_labels < 0) or np.any(training_labels >= num_classes):
        raise ValueError("Training labels contain an index outside CLASS_TO_INDEX.")

    class_counts = np.bincount(training_labels, minlength=num_classes)
    if np.any(class_counts == 0):
        missing_names = [
            name
            for name, class_index in CLASS_TO_INDEX.items()
            if class_counts[class_index] == 0
        ]
        raise ValueError(
            f"Cannot calculate class weights; no training examples for: "
            f"{', '.join(missing_names)}"
        )

    return training_labels.size / (num_classes * class_counts)


def add_sample_weights(
    training_dataset: tf.data.Dataset,
    class_weights: np.ndarray,
) -> tf.data.Dataset:
    """Add one class-derived sample weight to each label in each batch."""
    weights_tensor = tf.convert_to_tensor(class_weights, dtype=tf.float32)

    def attach_weights(
        images: tf.Tensor,
        labels: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        label_indices = tf.cast(labels, tf.int32)
        sample_weights = tf.gather(weights_tensor, label_indices)
        return images, label_indices, sample_weights

    return training_dataset.map(
        attach_weights,
        num_parallel_calls=tf.data.AUTOTUNE,
    )


def save_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    """Save the metrics from each training epoch as readable JSON."""
    serializable_history = {
        metric: [float(value) for value in values]
        for metric, values in history.items()
    }
    with output_path.open("w", encoding="utf-8") as history_file:
        json.dump(serializable_history, history_file, indent=2)


def save_metric_plot(
    history: dict[str, list[float]],
    metric_name: str,
    axis_label: str,
    output_path: Path,
) -> None:
    """Plot one training metric alongside its validation metric."""
    validation_name = f"val_{metric_name}"
    if metric_name not in history or validation_name not in history:
        raise ValueError(
            f"Training history must contain {metric_name!r} and "
            f"{validation_name!r}."
        )

    epoch_numbers = range(1, len(history[metric_name]) + 1)
    figure, axis = plt.subplots()
    axis.plot(epoch_numbers, history[metric_name], label=f"Training {axis_label}")
    axis.plot(
        epoch_numbers,
        history[validation_name],
        label=f"Validation {axis_label}",
    )
    axis.set_title(f"Training and Validation {axis_label}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel(axis_label)
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_training_plots(history: dict[str, list[float]], results_dir: Path) -> None:
    """Save accuracy and loss plots in the V3 results directory."""
    save_metric_plot(
        history,
        metric_name="accuracy",
        axis_label="Accuracy",
        output_path=results_dir / "accuracy.png",
    )
    save_metric_plot(
        history,
        metric_name="loss",
        axis_label="Loss",
        output_path=results_dir / "loss.png",
    )


def train_v3_model(
    epochs: int = EPOCHS,
    results_dir: Path = RESULTS_DIR,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, dict[str, float]]:
    """Train with weighted training data, then evaluate the held-out test set."""
    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")

    datasets, split_sizes = build_datasets()
    required_splits = ("Training", "Validation", "Testing")
    missing_splits = [name for name in required_splits if name not in datasets]
    if missing_splits:
        raise ValueError(f"Missing dataset split(s): {', '.join(missing_splits)}")

    # Derive weights exclusively from labels in the training dataset.
    training_labels = collect_training_labels(datasets["Training"])
    class_weights = calculate_class_weights(training_labels)
    weighted_training_dataset = add_sample_weights(
        datasets["Training"],
        class_weights,
    )

    print("Class weights:")
    for class_name, class_index in sorted(
        CLASS_TO_INDEX.items(), key=lambda item: item[1]
    ):
        print(f"  {class_name}: {class_weights[class_index]:.4f}")

    results_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = results_dir / "best_model.keras"
    final_model_path = results_dir / "final_model.keras"

    model = build_cnn_model_v2()
    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("\nDataset sizes:")
    for split_name in required_splits:
        print(f"  {split_name}: {split_sizes[split_name]} images")

    # Validation is unweighted; the test dataset is not used during fitting.
    history = model.fit(
        weighted_training_dataset,
        validation_data=datasets["Validation"],
        epochs=epochs,
        callbacks=callbacks,
    )

    save_training_history(history.history, results_dir / "training_history.json")
    save_training_plots(history.history, results_dir)
    model.save(final_model_path)
    print(f"Final V3 model saved to: {final_model_path}")

    # EarlyStopping restores the best validation-loss weights before this evaluation.
    test_metrics = model.evaluate(
        datasets["Testing"],
        return_dict=True,
        verbose=1,
    )
    test_loss = float(test_metrics["loss"])
    test_accuracy = float(test_metrics["accuracy"])
    print(f"V3 test loss: {test_loss:.4f}")
    print(f"V3 test accuracy: {test_accuracy:.4f}")

    return model, history, {"loss": test_loss, "accuracy": test_accuracy}


def main() -> None:
    train_v3_model()


if __name__ == "__main__":
    main()
