
import os
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

DATASET_PATH = Path("TrashType_Image_Dataset")

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# 2. DATASET STATISTICS
# ==========================================

total_images = 0
all_widths = []
all_heights = []
format_counts = Counter()
corrupted_images = []
class_counts = {}

print("\n========== DATASET EXPLORATION ==========\n")

for category in CLASSES:

    folder_path = DATASET_PATH / category

    if not folder_path.exists():
        print(f"Folder not found: {category}")
        continue

    image_files = [
        file for file in folder_path.iterdir()
        if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS
    ]

    class_counts[category] = len(image_files)
    total_images += len(image_files)

    for image_path in image_files:

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size

                all_widths.append(width)
                all_heights.append(height)

                format_counts[img.format] += 1

        except (OSError, ValueError, UnidentifiedImageError):
            corrupted_images.append(str(image_path))

# ==========================================
# 3. DISPLAY CLASS COUNTS
# ==========================================

print("CLASS DISTRIBUTION\n")

for category, count in class_counts.items():
    print(f"{category:<15}: {count}")

print(f"\nTotal Images: {total_images}")

# ==========================================
# 4. IMAGE DIMENSIONS
# ==========================================

if all_widths and all_heights:

    print("\nIMAGE DIMENSIONS\n")

    print(
        f"Minimum Dimensions: "
        f"{min(all_widths)} x {min(all_heights)}"
    )

    print(
        f"Maximum Dimensions: "
        f"{max(all_widths)} x {max(all_heights)}"
    )

    unique_dimensions = set(zip(all_widths, all_heights))

    print(f"Unique Dimensions: {len(unique_dimensions)}")

    if len(unique_dimensions) == 1:
        print("All valid images have the same dimensions.")
    else:
        print("Images have different dimensions.")

# ==========================================
# 5. IMAGE FORMATS
# ==========================================

print("\nIMAGE FORMATS\n")

for image_format, count in format_counts.items():
    print(f"{image_format}: {count}")

# ==========================================
# 6. CORRUPTED IMAGE CHECK
# ==========================================

print("\nCORRUPTED IMAGE REPORT\n")

print(f"Corrupted Images: {len(corrupted_images)}")

for image in corrupted_images:
    print(image)

# ==========================================
# 7. CLASS DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.bar(class_counts.keys(), class_counts.values())

plt.title("Dataset Class Distribution")
plt.xlabel("Waste Categories")
plt.ylabel("Number of Images")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# ==========================================
# 8. DISPLAY RANDOM SAMPLE IMAGES
# ==========================================

fig, axes = plt.subplots(6, 5, figsize=(15, 16))

for row, category in enumerate(CLASSES):

    folder_path = DATASET_PATH / category

    image_files = [
        file for file in folder_path.iterdir()
        if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS
    ]

    valid_images = []

    for image_path in image_files:
        try:
            with Image.open(image_path) as img:
                img.verify()
            valid_images.append(image_path)
        except (OSError, ValueError, UnidentifiedImageError):
            continue

    selected_images = random.sample(
        valid_images,
        min(5, len(valid_images))
    )

    for col in range(5):

        ax = axes[row, col]

        if col < len(selected_images):

            with Image.open(selected_images[col]) as img:
                ax.imshow(img.convert("RGB"))

            ax.set_title(category)

        ax.axis("off")

plt.suptitle("Random Sample Images from Each Class", fontsize=16)

plt.tight_layout()
plt.show()

print("\n========== EXPLORATION COMPLETED ==========\n")
