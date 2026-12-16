import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


# This archived utility lives two directories below the project root.
PROJECT_PATH = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_PATH / "data_split_manifest.csv"
IMAGE_SIZE = (256, 192)  # Pillow uses (width, height).
SPLIT_NAMES = ("Training", "Validation", "Testing")


def load_split_manifest(
    manifest_path: Path,
) -> dict[str, tuple[list[Path], list[str]]]:
    """Load the previously saved paths and labels without creating new splits."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}. "
            "Run data_preprocessing.py first to create it."
        )

    splits = {name: ([], []) for name in SPLIT_NAMES}
    required_columns = {"split", "image_path", "label"}

    with manifest_path.open("r", newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Manifest must contain the columns: split, image_path, label."
            )

        for row_number, row in enumerate(reader, start=2):
            split_name = row["split"]
            relative_path = row["image_path"]
            label = row["label"]

            if split_name not in splits:
                raise ValueError(
                    f"Unknown split {split_name!r} in manifest row {row_number}."
                )
            if not relative_path or not label:
                raise ValueError(f"Missing path or label in manifest row {row_number}.")

            image_path = (manifest_path.parent / relative_path).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image from manifest row {row_number} was not found: {image_path}"
                )

            paths, labels = splits[split_name]
            paths.append(image_path)
            labels.append(label)

    empty_splits = [name for name, (paths, _) in splits.items() if not paths]
    if empty_splits:
        raise ValueError(
            f"Manifest has no images for split(s): {', '.join(empty_splits)}"
        )

    return splits


def load_and_preprocess_image(image_path: Path) -> np.ndarray:
    """Read an image, convert to RGB, preserve aspect ratio, and normalize it."""
    try:
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            resized_image = ImageOps.contain(
                rgb_image,
                IMAGE_SIZE,
                method=Image.Resampling.LANCZOS,
            )

            # Pad any unused area so every image has the same array dimensions.
            canvas = Image.new("RGB", IMAGE_SIZE)
            left = (IMAGE_SIZE[0] - resized_image.width) // 2
            top = (IMAGE_SIZE[1] - resized_image.height) // 2
            canvas.paste(resized_image, (left, top))
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError(f"Could not read image {image_path}: {error}") from error

    # Convert just this image to float32 and normalize before moving to the next.
    image_array = np.array(canvas, dtype=np.float32)
    image_array /= 255.0
    return image_array


def preprocess_split(
    image_paths: list[Path], labels: list[str], split_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized image and aligned label arrays for one split."""
    if len(image_paths) != len(labels):
        raise ValueError(f"Paths and labels are misaligned in the {split_name} split.")

    images = np.empty(
        (len(image_paths), IMAGE_SIZE[1], IMAGE_SIZE[0], 3),
        dtype=np.float32,
    )
    for index, image_path in enumerate(image_paths):
        images[index] = load_and_preprocess_image(image_path)

    label_array = np.asarray(labels)
    return images, label_array


def print_verification_results(
    processed_splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Print array sizes, types, pixel range, and processed image counts."""
    for split_name, (images, labels) in processed_splits.items():
        print(f"{split_name} images shape: {images.shape}")
        print(f"{split_name} labels shape: {labels.shape}")
        print(f"{split_name} images dtype: {images.dtype}")
        print(f"{split_name} labels dtype: {labels.dtype}")
        print(f"{split_name} images successfully processed: {len(images)}\n")

    pixel_min = min(float(images.min()) for images, _ in processed_splits.values())
    pixel_max = max(float(images.max()) for images, _ in processed_splits.values())
    print(f"Pixel value range: {pixel_min} to {pixel_max}")


def main() -> None:
    manifest_splits = load_split_manifest(MANIFEST_PATH)
    processed_splits = {
        split_name: preprocess_split(paths, labels, split_name)
        for split_name, (paths, labels) in manifest_splits.items()
    }
    print_verification_results(processed_splits)


if __name__ == "__main__":
    main()
