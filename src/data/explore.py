
from pathlib import Path
from PIL import Image

# Dataset location
DATASET_PATH = Path("data/raw/GTSRB/GTSRB/Training")

# Get all 43 class folders
class_folders = sorted(
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

total_images = 0
class_counts = []
corrupted_images = []

print(f"Number of classes: {len(class_folders)}")
print("-" * 45)

for folder in class_folders:
    images = list(folder.glob("*.ppm"))
    count = len(images)

    total_images += count
    class_counts.append((folder.name, count))

    # Check image validity
    for image_path in images:
        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            corrupted_images.append(str(image_path))

    print(f"Class {folder.name}: {count} images")

print("-" * 45)
print(f"Total images: {total_images}")

smallest = min(class_counts, key=lambda x: x[1])
largest = max(class_counts, key=lambda x: x[1])

print(f"Smallest class: {smallest}")
print(f"Largest class: {largest}")
print(f"Corrupted images: {len(corrupted_images)}")
