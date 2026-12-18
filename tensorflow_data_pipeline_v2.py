"""TensorFlow input pipeline for the immutable Dataset V2 split manifest."""

import csv
from collections import Counter
from pathlib import Path

import tensorflow as tf

from tensorflow_data_pipeline import (
    BATCH_SIZE,
    CLASS_TO_INDEX,
    SHUFFLE_SEED,
    decode_resize_normalize,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "dataset_v2" / "combined_split_manifest.csv"
SPLIT_NAMES = ("Training", "Validation", "Testing")
ORIGINAL_SOURCE = "WasteWise original dataset"
SUPPLEMENTAL_SOURCE = (
    "Recyclable Waste Image Dataset v1 "
    "(Mendeley Data, DOI 10.17632/h5pxbsdz4m.1)"
)
EXPECTED_SPLIT_SIZES = {
    "Training": 2639,
    "Validation": 379,
    "Testing": 380,
}
EXPECTED_SOURCE_SPLIT_SIZES = {
    ("Training", ORIGINAL_SOURCE): 1768,
    ("Validation", ORIGINAL_SOURCE): 379,
    ("Testing", ORIGINAL_SOURCE): 380,
    ("Training", SUPPLEMENTAL_SOURCE): 871,
}
EXPECTED_CLASS_COUNTS = {
    "Training": {
        "cardboard": 711,
        "glass": 397,
        "metal": 377,
        "paper": 512,
        "plastic": 546,
        "trash": 96,
    },
    "Validation": {
        "cardboard": 61,
        "glass": 75,
        "metal": 61,
        "paper": 89,
        "plastic": 72,
        "trash": 21,
    },
    "Testing": {
        "cardboard": 60,
        "glass": 76,
        "metal": 62,
        "paper": 89,
        "plastic": 73,
        "trash": 20,
    },
}


def load_manifest(
    manifest_path: Path = MANIFEST_PATH,
    project_root: Path = PROJECT_ROOT,
) -> tuple[
    dict[str, tuple[list[str], list[int]]],
    dict[str, int],
    dict[str, Counter[str]],
    dict[tuple[str, str], int],
]:
    """Load rows and enforce the approved V2 split and class distributions."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset V2 manifest not found: {manifest_path}")

    split_rows = {split_name: ([], []) for split_name in SPLIT_NAMES}
    split_sizes = {split_name: 0 for split_name in SPLIT_NAMES}
    class_counts = {split_name: Counter() for split_name in SPLIT_NAMES}
    source_counts: Counter[tuple[str, str]] = Counter()
    seen_paths: set[Path] = set()
    required_columns = {
        "image_path",
        "class_name",
        "class_index",
        "split",
        "source_dataset",
        "label_status",
    }

    with manifest_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Dataset V2 manifest must contain: "
                "image_path, class_name, class_index, split, source_dataset, "
                "label_status."
            )

        for row_number, row in enumerate(reader, start=2):
            split_name = row["split"]
            class_name = row["class_name"].strip().lower()
            source_dataset = row["source_dataset"].strip()
            raw_path = row["image_path"]

            if split_name not in split_rows:
                raise ValueError(
                    f"Unknown split {split_name!r} in manifest row {row_number}."
                )
            if class_name not in CLASS_TO_INDEX:
                raise ValueError(
                    f"Unknown class {class_name!r} in manifest row {row_number}."
                )
            if not raw_path or not source_dataset:
                raise ValueError(
                    f"Missing image path or source in manifest row {row_number}."
                )
            try:
                class_index = int(row["class_index"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid class index in manifest row {row_number}."
                ) from error
            if class_index != CLASS_TO_INDEX[class_name]:
                raise ValueError(
                    f"Class/index mismatch in manifest row {row_number}: "
                    f"{class_name}={class_index}."
                )

            if source_dataset == ORIGINAL_SOURCE:
                if class_name not in Path(raw_path).parts:
                    raise ValueError(
                        f"Original image path does not match class in row "
                        f"{row_number}: {raw_path}."
                    )
            elif source_dataset == SUPPLEMENTAL_SOURCE:
                if split_name != "Training":
                    raise ValueError(
                        "Supplemental data must be assigned to Training only; "
                        f"row {row_number} is {split_name}."
                    )
                if "PROVISIONAL_FOLDER_LABEL" not in row["label_status"]:
                    raise ValueError(
                        f"Supplemental label status is not provisional in row "
                        f"{row_number}."
                    )
            else:
                raise ValueError(
                    f"Unrecognized source dataset in manifest row {row_number}: "
                    f"{source_dataset!r}."
                )

            listed_path = Path(raw_path)
            if listed_path.is_absolute():
                raise ValueError(
                    f"Manifest paths must be project-relative: {raw_path}."
                )
            image_path = (project_root / listed_path).resolve()
            try:
                image_path.relative_to(project_root.resolve())
            except ValueError as error:
                raise ValueError(
                    f"Image path escapes the project root in row {row_number}: "
                    f"{raw_path}."
                ) from error
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image from manifest row {row_number} was not found: "
                    f"{image_path}"
                )
            if image_path in seen_paths:
                raise ValueError(
                    f"Image appears more than once in the manifest: {image_path}"
                )
            seen_paths.add(image_path)

            paths, labels = split_rows[split_name]
            paths.append(str(image_path))
            labels.append(class_index)
            split_sizes[split_name] += 1
            class_counts[split_name][class_name] += 1
            source_counts[(split_name, source_dataset)] += 1

    for split_name, expected_count in EXPECTED_SPLIT_SIZES.items():
        if split_sizes[split_name] != expected_count:
            raise ValueError(
                f"Dataset V2 {split_name} count mismatch: expected "
                f"{expected_count}, found {split_sizes[split_name]}."
            )
        expected_classes = EXPECTED_CLASS_COUNTS[split_name]
        actual_classes = {
            class_name: class_counts[split_name][class_name]
            for class_name in CLASS_TO_INDEX
        }
        if actual_classes != expected_classes:
            raise ValueError(
                f"Dataset V2 {split_name} class counts mismatch: expected "
                f"{expected_classes}, found {actual_classes}."
            )

    if source_counts != Counter(EXPECTED_SOURCE_SPLIT_SIZES):
        raise ValueError(
            "Dataset V2 source/split counts mismatch: expected "
            f"{EXPECTED_SOURCE_SPLIT_SIZES}, found {dict(source_counts)}."
        )

    locked_path = (project_root / "external_test_images").resolve()
    for image_path in seen_paths:
        try:
            image_path.relative_to(locked_path)
        except ValueError:
            continue
        raise ValueError(
            f"Locked RealWaste evaluation image found in Dataset V2 manifest: "
            f"{image_path}"
        )

    return split_rows, split_sizes, class_counts, dict(source_counts)


def build_datasets(
    manifest_path: Path = MANIFEST_PATH,
    project_root: Path = PROJECT_ROOT,
    batch_size: int = BATCH_SIZE,
) -> tuple[dict[str, tf.data.Dataset], dict[str, int]]:
    """Build lazy datasets using the original pipeline's decoder and scaling."""
    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    split_rows, split_sizes, _, _ = load_manifest(manifest_path, project_root)
    datasets: dict[str, tf.data.Dataset] = {}

    for split_name, (image_paths, labels) in split_rows.items():
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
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
