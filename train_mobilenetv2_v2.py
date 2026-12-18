"""Train the Dataset V2 MobileNetV2 classification head."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from cnn_model_mobilenetv2 import build_mobilenetv2_model
from tensorflow_data_pipeline import BATCH_SIZE, CLASS_TO_INDEX
from tensorflow_data_pipeline_v2 import (
    SPLIT_NAMES,
    build_datasets,
    load_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results_mobilenetv2_v2"
STAGE_1_DIR = RESULTS_DIR / "stage1"
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5


def collect_training_labels(training_dataset: tf.data.Dataset) -> np.ndarray:
    """Collect integer labels from training batches only."""
    batches = [labels.numpy() for _, labels in training_dataset]
    if not batches:
        raise ValueError("The Dataset V2 training dataset contains no labels.")
    return np.concatenate(batches)


def calculate_class_weights(training_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calculate balanced class weights indexed by the existing class IDs."""
    num_classes = len(CLASS_TO_INDEX)
    if sorted(CLASS_TO_INDEX.values()) != list(range(num_classes)):
        raise ValueError("CLASS_TO_INDEX must contain contiguous indices from 0.")
    if training_labels.ndim != 1 or training_labels.size == 0:
        raise ValueError("Training labels must be a non-empty one-dimensional array.")
    if np.any(training_labels < 0) or np.any(training_labels >= num_classes):
        raise ValueError("Training labels contain an unknown class index.")

    counts = np.bincount(training_labels, minlength=num_classes)
    if np.any(counts == 0):
        missing = [
            name for name, index in CLASS_TO_INDEX.items() if counts[index] == 0
        ]
        raise ValueError(f"Cannot weight classes with no training samples: {missing}")
    weights = training_labels.size / (num_classes * counts)
    return counts, weights


def add_sample_weights(
    dataset: tf.data.Dataset,
    class_weights: np.ndarray,
) -> tf.data.Dataset:
    """Attach the training-derived sample weight to each training example."""
    weights_tensor = tf.convert_to_tensor(class_weights, dtype=tf.float32)

    def attach(images: tf.Tensor, labels: tf.Tensor):
        labels = tf.cast(labels, tf.int32)
        return images, labels, tf.gather(weights_tensor, labels)

    return dataset.map(attach, num_parallel_calls=tf.data.AUTOTUNE)


def save_history(history: dict[str, list[float]], path: Path) -> None:
    serializable = {
        key: [float(value) for value in values] for key, values in history.items()
    }
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def save_metric_plot(
    history: dict[str, list[float]],
    metric_name: str,
    axis_label: str,
    path: Path,
) -> None:
    validation_name = f"val_{metric_name}"
    if metric_name not in history or validation_name not in history:
        raise ValueError(f"History is missing {metric_name} or {validation_name}.")
    epochs = range(1, len(history[metric_name]) + 1)
    figure, axis = plt.subplots()
    axis.plot(epochs, history[metric_name], label=f"Training {axis_label}")
    axis.plot(
        epochs,
        history[validation_name],
        label=f"Validation {axis_label}",
    )
    axis.set(title=f"Dataset V2 Stage 1 {axis_label}", xlabel="Epoch", ylabel=axis_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_training_config(
    class_counts: np.ndarray,
    class_weights: np.ndarray,
    path: Path,
) -> None:
    class_names = sorted(CLASS_TO_INDEX, key=CLASS_TO_INDEX.get)
    config = {
        "dataset_manifest": "dataset_v2/combined_split_manifest.csv",
        "image_size": [192, 256],
        "channels": 3,
        "input_pipeline_normalization": "[0, 1]; MobileNetV2 rescaling layer maps to [-1, 1]",
        "batch_size": BATCH_SIZE,
        "stage": "frozen MobileNetV2 classification head",
        "epochs": EPOCHS,
        "early_stopping": {"monitor": "val_loss", "patience": EARLY_STOPPING_PATIENCE},
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "class_to_index": CLASS_TO_INDEX,
        "training_class_counts": {
            name: int(class_counts[CLASS_TO_INDEX[name]]) for name in class_names
        },
        "class_weights": {
            name: float(class_weights[CLASS_TO_INDEX[name]]) for name in class_names
        },
        "split_sizes": {"Training": 2639, "Validation": 379, "Testing": 380},
        "test_set_used_for_training_or_selection": False,
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def train_dataset_v2_head() -> dict[str, float]:
    """Train the frozen-base classification head with the V2 manifest."""
    if STAGE_1_DIR.exists():
        raise FileExistsError(
            f"Stage 1 output already exists; refusing to overwrite: {STAGE_1_DIR}"
        )
    _, split_sizes, class_counts, _ = load_manifest()
    datasets, dataset_sizes = build_datasets()
    if dataset_sizes != split_sizes:
        raise ValueError("Dataset sizes changed while building input datasets.")

    training_labels = collect_training_labels(datasets["Training"])
    counts, weights = calculate_class_weights(training_labels)
    weighted_training = add_sample_weights(datasets["Training"], weights)

    print("Dataset V2 training preflight:")
    for split_name in SPLIT_NAMES:
        print(f"  {split_name}: {split_sizes[split_name]} images")
        for class_name in CLASS_TO_INDEX:
            print(f"    {class_name}: {class_counts[split_name][class_name]}")
    print("\nClass weights calculated from Training labels only:")
    for class_name, class_index in sorted(
        CLASS_TO_INDEX.items(), key=lambda item: item[1]
    ):
        print(
            f"  {class_name}: count={counts[class_index]}, "
            f"weight={weights[class_index]:.6f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_1_DIR.mkdir()
    save_training_config(counts, weights, RESULTS_DIR / "training_config.json")
    weights_payload = {
        name: {
            "class_index": index,
            "training_count": int(counts[index]),
            "weight": float(weights[index]),
        }
        for name, index in CLASS_TO_INDEX.items()
    }
    (RESULTS_DIR / "class_weights.json").write_text(
        json.dumps(weights_payload, indent=2),
        encoding="utf-8",
    )

    model = build_mobilenetv2_model()
    best_model_path = STAGE_1_DIR / "best_model.keras"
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

    print(f"\nStarting frozen-base head training for up to {EPOCHS} epochs.")
    history = model.fit(
        weighted_training,
        validation_data=datasets["Validation"],
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    values = history.history
    if "val_loss" not in values or "val_accuracy" not in values:
        raise ValueError("Training history is missing validation metrics.")
    best_index = int(np.argmin(values["val_loss"]))
    result = {
        "best_epoch": float(best_index + 1),
        "best_val_loss": float(values["val_loss"][best_index]),
        "best_val_accuracy": float(values["val_accuracy"][best_index]),
    }
    save_history(values, STAGE_1_DIR / "history.json")
    save_metric_plot(values, "accuracy", "Accuracy", STAGE_1_DIR / "accuracy_plot.png")
    save_metric_plot(values, "loss", "Loss", STAGE_1_DIR / "loss_plot.png")
    model.save(STAGE_1_DIR / "final_model.keras")

    print(
        f"\nBest stage 1 result: epoch {int(result['best_epoch'])}, "
        f"val_loss={result['best_val_loss']:.4f}, "
        f"val_accuracy={result['best_val_accuracy']:.4f}"
    )
    print(f"Best checkpoint: {best_model_path}")
    print(f"Stage 1 outputs: {STAGE_1_DIR}")
    return result


def main() -> None:
    train_dataset_v2_head()


if __name__ == "__main__":
    main()
