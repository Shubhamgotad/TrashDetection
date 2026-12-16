"""Baseline Sequential CNN for six-class waste image classification."""

import tensorflow as tf


INPUT_SHAPE = (192, 256, 3)
NUM_CLASSES = 6


def build_cnn_model() -> tf.keras.Model:
    """Build and compile the baseline CNN classifier."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=INPUT_SHAPE),
            # Learn basic image features, then reduce spatial dimensions.
            tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            # Build on earlier features with a larger filter bank.
            tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            # Capture more complex patterns before classification.
            tf.keras.layers.Conv2D(128, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            # Flatten feature maps and classify into the six waste categories.
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="waste_classification_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn_model = build_cnn_model()
    cnn_model.summary()
