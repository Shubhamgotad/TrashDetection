"""Frozen MobileNetV2 transfer-learning model for waste classification."""

import math

import tensorflow as tf


INPUT_SHAPE = (192, 256, 3)
NUM_CLASSES = 6


def build_mobilenetv2_model() -> tf.keras.Model:
    """Build and compile a MobileNetV2-based waste classifier."""
    # Use ImageNet features as a frozen starting point for transfer learning.
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=INPUT_SHAPE,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="image")
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.1)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    # MobileNetV2 expects input values scaled from [0, 1] to [-1, 1].
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)
    # Keep the frozen base in inference mode, including its BatchNorm layers.
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="waste_classification_mobilenetv2",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    """Build the model and print its architecture and parameter counts."""
    model = build_mobilenetv2_model()
    model.summary()

    trainable_parameters = sum(
        int(math.prod(weight.shape)) for weight in model.trainable_weights
    )
    non_trainable_parameters = sum(
        int(math.prod(weight.shape)) for weight in model.non_trainable_weights
    )
    print(f"Total parameters: {model.count_params():,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Non-trainable parameters: {non_trainable_parameters:,}")


if __name__ == "__main__":
    main()
