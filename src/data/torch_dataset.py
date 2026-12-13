
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.preprocessing.image_preprocessing import preprocess_image


class TrafficSignTorchDataset(Dataset):

    def __init__(
        self,
        root_dir,
        split_file,
        mode="training",
        image_size=64
    ):
        self.root_dir = Path(root_dir)

        with open(split_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.samples = data[mode]
        self.image_size = image_size

        # Data augmentation for training only
        if mode == "training":
            self.transform = transforms.Compose([
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2
                ),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.08, 0.08),
                    scale=(0.9, 1.1)
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

        else:
            # Validation images remain unchanged
            self.transform = transforms.Compose([
                transforms.RandomRotation(degrees=5),
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = self.root_dir / sample["image"]
        label = sample["label"]

        with Image.open(image_path) as image:

            image = preprocess_image(
                image,
                self.image_size
            )

            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
