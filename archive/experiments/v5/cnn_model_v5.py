"""Version 5 CNN with batch normalization and three convolution blocks."""

import tensorflow as tf


INPUT_SHAPE = (192, 256, 3)
NUM_CLASSES = 6
DROPOUT_RATE = 0.3


def build_cnn_model_v5() -> tf.keras.Model:
    """Build and compile the Version 5 waste classification CNN."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=INPUT_SHAPE),
            # Augment training images while leaving inference images unchanged.
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            # Block 1: learn basic image features and reduce spatial dimensions.
            tf.keras.layers.Conv2D(32, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            # Block 2: learn more detailed features from the first block.
            tf.keras.layers.Conv2D(64, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            # Block 3: identify higher-level shapes and material patterns.
            tf.keras.layers.Conv2D(128, (3, 3), padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            # Summarize feature maps without flattening all spatial values.
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            # Regularize the dense classifier before producing class scores.
            tf.keras.layers.Dropout(DROPOUT_RATE),
            tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="waste_classification_cnn_v5",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn_model = build_cnn_model_v5()
    cnn_model.summary()
