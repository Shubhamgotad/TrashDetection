"""Version 2 CNN with data augmentation and global average pooling."""

import tensorflow as tf


INPUT_SHAPE = (192, 256, 3)
NUM_CLASSES = 6
DROPOUT_RATE = 0.3


def build_cnn_model_v2() -> tf.keras.Model:
    """Build and compile the Version 2 waste classification CNN."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=INPUT_SHAPE),
            # Random preprocessing layers augment inputs during training only.
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            # The convolutional feature-extraction blocks match the baseline.
            tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(128, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            # Pool each feature map to one value instead of flattening all pixels.
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            # Dropout regularizes the classifier by reducing co-adaptation.
            tf.keras.layers.Dropout(DROPOUT_RATE),
            tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="waste_classification_cnn_v2",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    cnn_model = build_cnn_model_v2()
    cnn_model.summary()
