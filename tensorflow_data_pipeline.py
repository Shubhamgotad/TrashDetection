import csv
from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "data_split_manifest.csv"
IMAGE_HEIGHT = 192
IMAGE_WIDTH = 256
BATCH_SIZE = 16
SHUFFLE_SEED = 42
SPLIT_NAMES = ("Training", "Validation", "Testing")
CLASS_TO_INDEX = {
    "cardboard": 0,
    "glass": 1,
    "metal": 2,
    "paper": 3,
    "plastic": 4,
    "trash": 5,
}


def load_manifest(
    manifest_path: Path,
    project_root: Path,
) -> tuple[dict[str, tuple[list[str], list[int]]], dict[str, int]]:
    """Read and validate the saved split paths and labels from the CSV."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    split_rows = {split_name: ([], []) for split_name in SPLIT_NAMES}
    split_sizes = {split_name: 0 for split_name in SPLIT_NAMES}
    required_columns = {"split", "image_path", "label"}
    seen_paths: set[Path] = set()

    with manifest_path.open("r", newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Manifest must contain the columns: split, image_path, label."
            )

        for row_number, row in enumerate(reader, start=2):
            split_name = row["split"]
            raw_path = row["image_path"]
            label = row["label"]

            if split_name not in split_rows:
                raise ValueError(
                    f"Unknown split {split_name!r} in manifest row {row_number}."
                )
            if not raw_path or not label:
                raise ValueError(f"Missing path or label in manifest row {row_number}.")
            if label not in CLASS_TO_INDEX:
                raise ValueError(
                    f"Unknown class {label!r} in manifest row {row_number}."
                )

            listed_path = Path(raw_path)
            image_path = (
                listed_path if listed_path.is_absolute() else project_root / listed_path
            ).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image from manifest row {row_number} was not found: {image_path}"
                )
            if image_path in seen_paths:
                raise ValueError(
                    f"Image appears more than once in the manifest: {image_path}"
                )
            seen_paths.add(image_path)

            image_paths, labels = split_rows[split_name]
            image_paths.append(str(image_path))
            labels.append(CLASS_TO_INDEX[label])
            split_sizes[split_name] += 1

    empty_splits = [name for name, size in split_sizes.items() if size == 0]
    if empty_splits:
        raise ValueError(
            f"Manifest has no images for split(s): {', '.join(empty_splits)}"
        )

    return split_rows, split_sizes


def decode_resize_normalize(
    image_path: tf.Tensor,
    label: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Decode one JPEG as RGB, resize it, and scale pixels to [0, 1]."""
    image_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image_bytes, channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMAGE_HEIGHT, IMAGE_WIDTH])
    image = tf.ensure_shape(image, [IMAGE_HEIGHT, IMAGE_WIDTH, 3])
    return image, label


def build_datasets(
    manifest_path: Path = MANIFEST_PATH,
    project_root: Path = PROJECT_ROOT,
    batch_size: int = BATCH_SIZE,
) -> tuple[dict[str, tf.data.Dataset], dict[str, int]]:
    """Create lazy, separate TensorFlow datasets from the saved manifest."""
    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    split_rows, split_sizes = load_manifest(manifest_path, project_root)
    datasets: dict[str, tf.data.Dataset] = {}

    for split_name, (image_paths, labels) in split_rows.items():
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

        # Shuffle path/label pairs only; image decoding remains lazy and bounded.
        if split_name == "Training":
            dataset = dataset.shuffle(
                buffer_size=split_sizes[split_name],
                seed=SHUFFLE_SEED,
                reshuffle_each_iteration=True,
            )

        dataset = dataset.map(
            decode_resize_normalize,
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        datasets[split_name] = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return datasets, split_sizes


def main() -> None:
    datasets, split_sizes = build_datasets()

    print("Class mapping:")
    for class_name, class_index in CLASS_TO_INDEX.items():
        print(f"  {class_name}: {class_index}")

    print("\nDataset sizes:")
    for split_name in SPLIT_NAMES:
        print(f"  {split_name}: {split_sizes[split_name]} images")

    sample_images, sample_labels = next(iter(datasets["Training"]))
    print("\nOne training batch:")
    print(f"  Images shape: {sample_images.shape}")
    print(f"  Labels shape: {sample_labels.shape}")


if __name__ == "__main__":
    main()
