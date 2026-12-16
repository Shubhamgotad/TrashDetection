"""Train and evaluate Version 2 of the waste classification CNN."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from cnn_model_v2 import build_cnn_model_v2
from tensorflow_data_pipeline import build_datasets


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results_v2"
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 4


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
    """Save accuracy and loss plots in the V2 results directory."""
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


def train_v2_model(
    epochs: int = EPOCHS,
    results_dir: Path = RESULTS_DIR,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, dict[str, float]]:
    """Train V2 with training/validation data, then evaluate on test data."""
    if epochs <= 0:
        raise ValueError("The number of epochs must be a positive integer.")

    datasets, split_sizes = build_datasets()
    required_splits = ("Training", "Validation", "Testing")
    missing_splits = [name for name in required_splits if name not in datasets]
    if missing_splits:
        raise ValueError(f"Missing dataset split(s): {', '.join(missing_splits)}")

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

    print("Dataset sizes:")
    for split_name in required_splits:
        print(f"  {split_name}: {split_sizes[split_name]} images")

    # The test dataset is excluded from fitting, validation, and callbacks.
    history = model.fit(
        datasets["Training"],
        validation_data=datasets["Validation"],
        epochs=epochs,
        callbacks=callbacks,
    )

    save_training_history(history.history, results_dir / "training_history.json")
    save_training_plots(history.history, results_dir)
    model.save(final_model_path)
    print(f"Final V2 model saved to: {final_model_path}")

    # Evaluate the held-out test data only after training and model selection finish.
    test_metrics = model.evaluate(
        datasets["Testing"],
        return_dict=True,
        verbose=1,
    )
    test_loss = float(test_metrics["loss"])
    test_accuracy = float(test_metrics["accuracy"])
    print(f"V2 test loss: {test_loss:.4f}")
    print(f"V2 test accuracy: {test_accuracy:.4f}")

    return model, history, {"loss": test_loss, "accuracy": test_accuracy}


def main() -> None:
    train_v2_model()


if __name__ == "__main__":
    main()
