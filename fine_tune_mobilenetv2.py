"""Fine-tune the final MobileNetV2 layers using the saved Stage 1 model."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from tensorflow_data_pipeline import CLASS_TO_INDEX, build_datasets


PROJECT_ROOT = Path(__file__).resolve().parent
STAGE_1_MODEL_PATH = PROJECT_ROOT / "results_mobilenetv2" / "best_model.keras"
RESULTS_DIR = PROJECT_ROOT / "results_mobilenetv2_finetuned"
EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 1e-5
LAYERS_TO_UNFREEZE = 30
INPUT_SHAPE = (192, 256, 3)


def collect_training_labels(training_dataset: tf.data.Dataset) -> np.ndarray:
    """Collect integer labels from batches in the training dataset only."""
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
    """Attach a class-derived sample weight to each training example."""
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


def find_mobilenetv2_base(model: tf.keras.Model) -> tf.keras.Model:
    """Find and validate the nested MobileNetV2 feature-extractor model."""
    base_models = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    ]
    if len(base_models) != 1:
        raise ValueError(
            "Expected exactly one nested MobileNetV2 base model; "
            f"found {len(base_models)}."
        )

    base_model = base_models[0]
    if len(base_model.layers) < LAYERS_TO_UNFREEZE:
        raise ValueError(
            f"MobileNetV2 base has only {len(base_model.layers)} layers; "
            f"at least {LAYERS_TO_UNFREEZE} are required."
        )
    return base_model


def configure_fine_tuning(model: tf.keras.Model) -> tf.keras.Model:
    """Unfreeze the final 30 base layers except BatchNormalization layers."""
    if tuple(model.input_shape[1:]) != INPUT_SHAPE:
        raise ValueError(
            f"Expected model input shape {INPUT_SHAPE}, found {model.input_shape[1:]}."
        )
    if model.output_shape[-1] != len(CLASS_TO_INDEX):
        raise ValueError(
            "Model output class count does not match CLASS_TO_INDEX."
        )

    base_model = find_mobilenetv2_base(model)
    # Enable the base first, then explicitly freeze all but the final 30 layers.
    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = False
    for layer in base_model.layers[-LAYERS_TO_UNFREEZE:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    # Keep the classification head trainable while preserving the original graph,
    # including augmentation and MobileNetV2 input rescaling layers.
    base_index = model.layers.index(base_model)
    for layer in model.layers[base_index + 1 :]:
        layer.trainable = True

    batch_norm_layers = [
        layer
        for layer in base_model.layers
        if isinstance(layer, tf.keras.layers.BatchNormalization)
    ]
    if any(layer.trainable for layer in batch_norm_layers):
        raise ValueError("All MobileNetV2 BatchNormalization layers must remain frozen.")

    return base_model


def save_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    """Save per-epoch training metrics as readable JSON."""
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
    """Plot a training metric and its validation counterpart."""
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
    axis.set_title(f"Fine-Tuning Training and Validation {axis_label}")
    axis.set_xlabel("Epoch")
    axis.set_ylabel(axis_label)
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_training_plots(history: dict[str, list[float]], results_dir: Path) -> None:
    """Save accuracy and loss plots in the fine-tuning results directory."""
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


def fine_tune_mobilenetv2(
    epochs: int = EPOCHS,
    stage_1_model_path: Path = STAGE_1_MODEL_PATH,
    results_dir: Path = RESULTS_DIR,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, dict[str, float]]:
    """Fine-tune a Stage 1 checkpoint using weighted training data only."""
    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")
    if not stage_1_model_path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {stage_1_model_path}")
    if results_dir.exists() and not results_dir.is_dir():
        raise NotADirectoryError(f"Results path is not a directory: {results_dir}")

    # Load the Stage 1 model to preserve its weights and augmentation graph.
    model = tf.keras.models.load_model(stage_1_model_path)
    base_model = configure_fine_tuning(model)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    datasets, split_sizes = build_datasets()
    required_splits = ("Training", "Validation")
    missing_splits = [name for name in required_splits if name not in datasets]
    if missing_splits:
        raise ValueError(f"Missing dataset split(s): {', '.join(missing_splits)}")

    # Class weights use labels from Training only; no extra rescaling is applied.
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
    trainable_base_count = sum(layer.trainable for layer in base_model.layers)
    frozen_batch_norm_count = sum(
        isinstance(layer, tf.keras.layers.BatchNormalization) and not layer.trainable
        for layer in base_model.layers
    )
    print(f"\nTrainable MobileNetV2 layers: {trainable_base_count}")
    print(f"Frozen MobileNetV2 BatchNormalization layers: {frozen_batch_norm_count}")

    results_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = results_dir / "best_model.keras"
    final_model_path = results_dir / "final_model.keras"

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

    # Keep validation unweighted; the Testing dataset is not used in this stage.
    history = model.fit(
        weighted_training_dataset,
        validation_data=datasets["Validation"],
        epochs=epochs,
        callbacks=callbacks,
    )

    history_values = history.history
    if "val_loss" not in history_values or "val_accuracy" not in history_values:
        raise ValueError("Training history is missing validation loss or accuracy.")

    best_epoch_index = int(np.argmin(history_values["val_loss"]))
    best_validation_loss = float(history_values["val_loss"][best_epoch_index])
    best_validation_accuracy = float(history_values["val_accuracy"][best_epoch_index])

    save_training_history(history_values, results_dir / "history.json")
    save_training_plots(history_values, results_dir)
    model.save(final_model_path)

    print(f"\nFine-tuning completed after {len(history.epoch)} epoch(s).")
    print(f"Best epoch: {best_epoch_index + 1}")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Validation accuracy at best epoch: {best_validation_accuracy:.4f}")
    print(f"Best checkpoint saved to: {best_model_path}")
    print(f"Final fine-tuned model saved to: {final_model_path}")
    print(f"History and plots saved in: {results_dir}")

    return model, history, {
        "best_val_loss": best_validation_loss,
        "best_val_accuracy": best_validation_accuracy,
    }


def main() -> None:
    fine_tune_mobilenetv2()


if __name__ == "__main__":
    main()
