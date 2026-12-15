import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split


# Resolve the dataset relative to this script so it runs from any working directory.
DATASET_PATH = Path(__file__).resolve().parent / "TrashType_Image_Dataset"
MANIFEST_PATH = Path(__file__).resolve().parent / "data_split_manifest.csv"
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
RANDOM_STATE = 42


def load_image_paths(dataset_path: Path) -> tuple[list[Path], list[str]]:
    """Collect JPEG paths and class labels from the expected class folders."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
    if not dataset_path.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_path}")

    missing_folders = [
        class_name
        for class_name in CLASS_NAMES
        if not (dataset_path / class_name).is_dir()
    ]
    if missing_folders:
        names = ", ".join(missing_folders)
        raise FileNotFoundError(f"Missing or invalid class folder(s): {names}")

    image_paths: list[Path] = []
    labels: list[str] = []

    for class_name in CLASS_NAMES:
        class_folder = dataset_path / class_name
        # Sorting makes the input order stable before applying the seeded split.
        class_images = sorted(
            path
            for path in class_folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not class_images:
            raise ValueError(f"No JPEG images found in class folder: {class_folder}")

        image_paths.extend(class_images)
        labels.extend([class_name] * len(class_images))

    return image_paths, labels


def create_stratified_splits(
    image_paths: list[Path], labels: list[str]
) -> dict[str, tuple[list[Path], list[str]]]:
    """Split into 70% train, 15% validation, and 15% test data."""
    # First reserve 30% for validation and testing; stratification preserves
    # each class's share in both the training and held-out portions.
    train_paths, held_out_paths, train_labels, held_out_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    # Divide the held-out 30% equally to produce approximately 15% validation
    # and 15% testing data, stratifying again by class.
    validation_paths, test_paths, validation_labels, test_labels = train_test_split(
        held_out_paths,
        held_out_labels,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=held_out_labels,
    )

    return {
        "Training": (train_paths, train_labels),
        "Validation": (validation_paths, validation_labels),
        "Testing": (test_paths, test_labels),
    }


def verify_no_overlap(
    splits: dict[str, tuple[list[Path], list[str]]], total_images: int
) -> None:
    """Ensure each discovered image is assigned to exactly one split."""
    split_paths = {
        name: {path.resolve() for path, _ in zip(paths, labels)}
        for name, (paths, labels) in splits.items()
    }
    split_names = list(split_paths)

    for index, name in enumerate(split_names):
        for other_name in split_names[index + 1 :]:
            if not split_paths[name].isdisjoint(split_paths[other_name]):
                raise RuntimeError(f"Image overlap found between {name} and {other_name}.")

    if sum(len(paths) for paths, _ in splits.values()) != total_images:
        raise RuntimeError("Some images were omitted or assigned more than once.")


def print_split_summary(
    splits: dict[str, tuple[list[Path], list[str]]], total_images: int
) -> None:
    """Print dataset sizes and class counts for each split."""
    print(f"Total number of images: {total_images}")

    for split_name, (paths, labels) in splits.items():
        class_counts = Counter(labels)
        print(f"\n{split_name} images: {len(paths)}")
        for class_name in CLASS_NAMES:
            print(f"  {class_name:<10} {class_counts[class_name]}")


def save_split_manifest(
    splits: dict[str, tuple[list[Path], list[str]]], manifest_path: Path
) -> None:
    """Save the existing split assignments so later stages can reuse them."""
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(("split", "image_path", "label"))

        for split_name, (paths, labels) in splits.items():
            for image_path, label in zip(paths, labels):
                # Relative paths keep the manifest usable if the project moves.
                relative_path = image_path.relative_to(MANIFEST_PATH.parent)
                writer.writerow((split_name, relative_path.as_posix(), label))


def main() -> None:
    image_paths, labels = load_image_paths(DATASET_PATH)
    splits = create_stratified_splits(image_paths, labels)
    verify_no_overlap(splits, len(image_paths))
    print_split_summary(splits, len(image_paths))
    save_split_manifest(splits, MANIFEST_PATH)
    print(f"\nSplit manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
