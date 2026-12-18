
"""Predict the waste category of a single image using fine-tuned MobileNetV2."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_ROOT
    / "results_mobilenetv2_finetuned"
    / "best_model.keras"
)

IMAGE_HEIGHT = 192
IMAGE_WIDTH = 256

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]


def load_classification_model() -> tf.keras.Model:
    """Load the trained classification model."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess_image(image_path: Path) -> tf.Tensor:
    """Decode, resize, and normalize an image like the training pipeline."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bytes = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )

    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMAGE_HEIGHT, IMAGE_WIDTH])
    image = tf.ensure_shape(image, [IMAGE_HEIGHT, IMAGE_WIDTH, 3])

    # Add batch dimension: (192, 256, 3) -> (1, 192, 256, 3)
    image = tf.expand_dims(image, axis=0)

    return image


def predict_image(
    model: tf.keras.Model,
    image_path: Path,
) -> None:
    """Predict and display the category and class scores."""
    image_tensor = preprocess_image(image_path)

    predictions = model.predict(image_tensor, verbose=0)[0]

    if predictions.shape != (len(CLASS_NAMES),):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} class scores, "
            f"received {predictions.shape}."
        )

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    print("\n========== WASTE CLASSIFICATION ==========")
    print(f"Image: {image_path.name}")
    print(f"Predicted category: {predicted_class}")
    print(f"Confidence score: {confidence:.2f}%")

    print("\nClass scores:")

    sorted_indices = np.argsort(predictions)[::-1]

    for index in sorted_indices:
        print(
            f"  {CLASS_NAMES[index]:<12} "
            f"{predictions[index] * 100:.2f}%"
        )

    print("==========================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a waste image using fine-tuned MobileNetV2."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the image you want to classify.",
    )

    args = parser.parse_args()

    print("Loading fine-tuned MobileNetV2 model...")
    model = load_classification_model()
    print("Model loaded successfully.")

    predict_image(model, args.image)


if __name__ == "__main__":
    main()
