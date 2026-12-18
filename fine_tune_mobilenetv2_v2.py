"""Fine-tune the Dataset V2 MobileNetV2 model on the training split only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow_data_pipeline import BATCH_SIZE, CLASS_TO_INDEX
from tensorflow_data_pipeline_v2 import (
    SPLIT_NAMES,
    build_datasets,
    load_manifest,
)
from train_mobilenetv2_v2 import (
    add_sample_weights,
    calculate_class_weights,
    collect_training_labels,
    save_history,
    save_metric_plot,
)


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results_mobilenetv2_v2"
STAGE_1_MODEL_PATH = RESULTS_DIR / "stage1" / "best_model.keras"
FINE_TUNED_DIR = RESULTS_DIR / "finetuned"
EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 1e-5
LAYERS_TO_UNFREEZE = 30
INPUT_SHAPE = (192, 256, 3)
CLASS_NAMES = tuple(
    name for name, _ in sorted(CLASS_TO_INDEX.items(), key=lambda item: item[1])
)
CLASS_INDICES = tuple(CLASS_TO_INDEX[name] for name in CLASS_NAMES)


def configure_fine_tuning(model: tf.keras.Model) -> tf.keras.Model:
    """Unfreeze the final 30 MobileNetV2 layers, keeping BatchNorm frozen."""
    if tuple(model.input_shape[1:]) != INPUT_SHAPE:
        raise ValueError(
            f"Expected model input shape {INPUT_SHAPE}, found {model.input_shape[1:]}."
        )
    if model.output_shape[-1] != len(CLASS_TO_INDEX):
        raise ValueError("Model output does not match the six WasteWise classes.")

    base_models = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    ]
    if len(base_models) != 1:
        raise ValueError(
            f"Expected one nested MobileNetV2 base model; found {len(base_models)}."
        )
    base_model = base_models[0]
    if len(base_model.layers) < LAYERS_TO_UNFREEZE:
        raise ValueError(
            f"MobileNetV2 has {len(base_model.layers)} layers; "
            f"{LAYERS_TO_UNFREEZE} are required."
        )

    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = False
    for layer in base_model.layers[-LAYERS_TO_UNFREEZE:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    base_index = model.layers.index(base_model)
    for layer in model.layers[base_index + 1 :]:
        layer.trainable = True
    if any(
        isinstance(layer, tf.keras.layers.BatchNormalization) and layer.trainable
        for layer in base_model.layers
    ):
        raise ValueError("MobileNetV2 BatchNormalization layers must remain frozen.")
    return base_model


def save_fine_tuning_config(class_counts: np.ndarray, weights: np.ndarray) -> None:
    payload = {
        "dataset_manifest": "dataset_v2/combined_split_manifest.csv",
        "stage": "fine-tuning",
        "initial_checkpoint": "results_mobilenetv2_v2/stage1/best_model.keras",
        "layers_to_unfreeze": LAYERS_TO_UNFREEZE,
        "batch_normalization_layers_trainable": False,
        "epochs": EPOCHS,
        "early_stopping": {"monitor": "val_loss", "patience": EARLY_STOPPING_PATIENCE},
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "class_weights_from_training_only": {
            name: {
                "class_index": index,
                "training_count": int(class_counts[index]),
                "weight": float(weights[index]),
            }
            for name, index in CLASS_TO_INDEX.items()
        },
        "test_set_used_for_training_or_selection": False,
    }
    (FINE_TUNED_DIR / "fine_tuning_config.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def save_validation_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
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
        title="Dataset V2 Fine-Tuned Validation Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def fine_tune_dataset_v2() -> dict[str, float]:
    """Fine-tune and report validation metrics without touching test data."""
    if not STAGE_1_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset V2 stage 1 checkpoint not found: {STAGE_1_MODEL_PATH}"
        )
    if FINE_TUNED_DIR.exists():
        raise FileExistsError(
            f"Fine-tuned output already exists; refusing to overwrite: {FINE_TUNED_DIR}"
        )
    _, split_sizes, class_counts, _ = load_manifest()
    datasets, actual_sizes = build_datasets()
    if actual_sizes != split_sizes:
        raise ValueError("Dataset V2 split sizes changed while building datasets.")

    labels = collect_training_labels(datasets["Training"])
    counts, weights = calculate_class_weights(labels)
    weighted_training = add_sample_weights(datasets["Training"], weights)
    model = tf.keras.models.load_model(STAGE_1_MODEL_PATH)
    base_model = configure_fine_tuning(model)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    print("Dataset V2 fine-tuning preflight:")
    for split_name in SPLIT_NAMES:
        print(f"  {split_name}: {split_sizes[split_name]} images")
        for name in CLASS_TO_INDEX:
            print(f"    {name}: {class_counts[split_name][name]}")
    print(
        f"\nTrainable MobileNetV2 base layers: "
        f"{sum(layer.trainable for layer in base_model.layers)}"
    )
    print(
        "Frozen MobileNetV2 BatchNormalization layers: "
        f"{sum(isinstance(layer, tf.keras.layers.BatchNormalization) and not layer.trainable for layer in base_model.layers)}"
    )

    FINE_TUNED_DIR.mkdir(parents=True)
    save_fine_tuning_config(counts, weights)
    best_model_path = FINE_TUNED_DIR / "best_model.keras"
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

    print(f"\nStarting Dataset V2 fine-tuning for up to {EPOCHS} epochs.")
    history = model.fit(
        weighted_training,
        validation_data=datasets["Validation"],
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    values = history.history
    if "val_loss" not in values or "val_accuracy" not in values:
        raise ValueError("Fine-tuning history is missing validation metrics.")
    best_index = int(np.argmin(values["val_loss"]))
    best_result = {
        "best_epoch": float(best_index + 1),
        "best_val_loss": float(values["val_loss"][best_index]),
        "best_val_accuracy": float(values["val_accuracy"][best_index]),
    }
    save_history(values, FINE_TUNED_DIR / "history.json")
    save_metric_plot(
        values,
        "accuracy",
        "Accuracy",
        FINE_TUNED_DIR / "accuracy_plot.png",
    )
    save_metric_plot(values, "loss", "Loss", FINE_TUNED_DIR / "loss_plot.png")
    model.save(FINE_TUNED_DIR / "final_model.keras")

    best_model = tf.keras.models.load_model(best_model_path)
    validation_metrics = best_model.evaluate(
        datasets["Validation"],
        return_dict=True,
        verbose=1,
    )
    probabilities = best_model.predict(datasets["Validation"], verbose=1)
    predicted = np.argmax(probabilities, axis=1)
    true_batches = [batch_labels.numpy() for _, batch_labels in datasets["Validation"]]
    true_labels = np.concatenate(true_batches)
    if len(true_labels) != len(predicted) or len(true_labels) != 379:
        raise ValueError("Validation prediction count does not equal 379.")

    matrix = confusion_matrix(true_labels, predicted, labels=CLASS_INDICES)
    report = classification_report(
        true_labels,
        predicted,
        labels=CLASS_INDICES,
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4,
    )
    report_path = FINE_TUNED_DIR / "validation_report.txt"
    report_path.write_text(
        f"Validation loss: {float(validation_metrics['loss']):.4f}\n"
        f"Validation accuracy: {float(validation_metrics['accuracy']):.4f}\n\n"
        f"{report}\n"
        "Confusion matrix (rows=true, columns=predicted):\n"
        f"{json.dumps(matrix.tolist(), indent=2)}\n",
        encoding="utf-8",
    )
    save_validation_confusion_matrix(
        matrix,
        FINE_TUNED_DIR / "validation_confusion_matrix.png",
    )

    print(
        f"\nBest fine-tuning result: epoch {int(best_result['best_epoch'])}, "
        f"val_loss={best_result['best_val_loss']:.4f}, "
        f"val_accuracy={best_result['best_val_accuracy']:.4f}"
    )
    print(f"Validation report: {report_path}")
    print("Test data was not evaluated.")
    return best_result


def main() -> None:
    fine_tune_dataset_v2()


if __name__ == "__main__":
    main()
