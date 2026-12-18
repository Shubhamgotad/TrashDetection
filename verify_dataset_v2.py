"""Decode and verify every Dataset V2 image without model training/evaluation."""

from collections import Counter

import numpy as np

from tensorflow_data_pipeline import (
    BATCH_SIZE,
    CLASS_TO_INDEX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
)
from tensorflow_data_pipeline_v2 import (
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_SIZES,
    SPLIT_NAMES,
    build_datasets,
    load_manifest,
)


def verify_dataset_v2() -> None:
    """Validate manifest counts and decode every image in each declared split."""
    _, manifest_sizes, manifest_classes, source_counts = load_manifest()
    datasets, dataset_sizes = build_datasets()

    if dataset_sizes != EXPECTED_SPLIT_SIZES:
        raise ValueError(
            f"Dataset sizes changed between manifest reads: {dataset_sizes}."
        )

    print("Dataset V2 input verification")
    print("Class mapping:")
    for name, index in sorted(CLASS_TO_INDEX.items(), key=lambda item: item[1]):
        print(f"  {name}: {index}")

    print(f"\nImage preprocessing: RGB {IMAGE_HEIGHT}x{IMAGE_WIDTH}, float32 [0, 1]")
    print(f"Batch size: {BATCH_SIZE}")
    print("\nManifest counts:")
    for split_name in SPLIT_NAMES:
        print(f"  {split_name}: {manifest_sizes[split_name]}")
        for class_name in CLASS_TO_INDEX:
            print(
                f"    {class_name}: "
                f"{manifest_classes[split_name][class_name]}"
            )
    print("\nSource counts:")
    for (split_name, source_name), count in sorted(source_counts.items()):
        print(f"  {split_name} | {source_name}: {count}")

    loaded_sizes: dict[str, int] = {}
    loaded_class_counts: dict[str, Counter[str]] = {}
    for split_name in SPLIT_NAMES:
        image_count = 0
        label_counts: Counter[str] = Counter()
        for images, labels in datasets[split_name]:
            image_array = images.numpy()
            label_array = labels.numpy()
            if image_array.ndim != 4 or image_array.shape[1:] != (
                IMAGE_HEIGHT,
                IMAGE_WIDTH,
                3,
            ):
                raise ValueError(
                    f"Unexpected decoded tensor shape for {split_name}: "
                    f"{image_array.shape}."
                )
            if not np.isfinite(image_array).all():
                raise ValueError(f"Non-finite image values in {split_name}.")
            if image_array.min() < 0.0 or image_array.max() > 1.0:
                raise ValueError(
                    f"Pixel values outside [0, 1] in {split_name}: "
                    f"{image_array.min()}..{image_array.max()}."
                )
            if label_array.ndim != 1:
                raise ValueError(f"Unexpected label tensor shape: {label_array.shape}")
            image_count += int(label_array.size)
            for label_index, count in zip(
                *np.unique(label_array, return_counts=True)
            ):
                class_name = next(
                    name
                    for name, index in CLASS_TO_INDEX.items()
                    if index == int(label_index)
                )
                label_counts[class_name] += int(count)

        if image_count != EXPECTED_SPLIT_SIZES[split_name]:
            raise ValueError(
                f"Decoded {split_name} count mismatch: expected "
                f"{EXPECTED_SPLIT_SIZES[split_name]}, found {image_count}."
            )
        expected_classes = EXPECTED_CLASS_COUNTS[split_name]
        actual_classes = {
            name: label_counts[name] for name in CLASS_TO_INDEX
        }
        if actual_classes != expected_classes:
            raise ValueError(
                f"Decoded {split_name} class counts mismatch: expected "
                f"{expected_classes}, found {actual_classes}."
            )
        loaded_sizes[split_name] = image_count
        loaded_class_counts[split_name] = label_counts

    print("\nDecoded image counts and class distributions:")
    for split_name in SPLIT_NAMES:
        print(f"  {split_name}: {loaded_sizes[split_name]} images")
        for class_name in CLASS_TO_INDEX:
            print(
                f"    {class_name}: "
                f"{loaded_class_counts[split_name][class_name]}"
            )
    training_total = loaded_sizes["Training"]
    print("\nClass weights calculated from decoded Training labels:")
    for class_name in CLASS_TO_INDEX:
        class_count = loaded_class_counts["Training"][class_name]
        weight = training_total / (len(CLASS_TO_INDEX) * class_count)
        print(f"  {class_name}: count={class_count}, weight={weight:.6f}")
    print("\nPASS: every image decoded; split counts and class mapping match V2.")
    print("PASS: supplemental rows are training-only; test data was not used for evaluation.")


if __name__ == "__main__":
    verify_dataset_v2()
