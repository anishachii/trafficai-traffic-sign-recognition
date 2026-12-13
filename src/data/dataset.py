
from pathlib import Path
import csv

from PIL import Image

from src.preprocessing.image_preprocessing import preprocess_image


class GTSRBDataset:
    """Read GTSRB images and their class labels."""

    def __init__(self, root_dir, image_size=224):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.samples = []

        self._load_annotations()

    def _load_annotations(self):
        for class_dir in sorted(self.root_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            csv_files = list(class_dir.glob("GT-*.csv"))

            for csv_file in csv_files:
                with open(csv_file, "r", newline="", encoding="utf-8-sig") as file:
                    reader = csv.DictReader(file, delimiter=";")

                    for row in reader:
                        image_path = class_dir / row["Filename"]
                        label = int(row["ClassId"])

                        self.samples.append((image_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = preprocess_image(image, self.image_size)

        return image, label
