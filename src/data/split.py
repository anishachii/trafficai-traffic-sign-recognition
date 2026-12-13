
import json
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from src.data.dataset import GTSRBDataset


def create_dataset_split(root_dir, random_state=42):
    """Create a stratified 80/20 split without sequence leakage."""

    dataset = GTSRBDataset(root_dir)

    labels = []
    groups = []

    for image_path, label in dataset.samples:
        labels.append(label)

        # Keep images from the same sequence together.
        sequence_id = (
            image_path.parent.name
            + "_"
            + image_path.stem.split("_")[0]
        )

        groups.append(sequence_id)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    train_indices, val_indices = next(
        splitter.split(dataset.samples, labels, groups)
    )

    return train_indices, val_indices


def verify_no_group_leakage(root_dir, train_indices, val_indices):
    """Verify that no sequence appears in both datasets."""

    dataset = GTSRBDataset(root_dir)

    def get_groups(indices):
        return {
            dataset.samples[i][0].parent.name
            + "_"
            + dataset.samples[i][0].stem.split("_")[0]
            for i in indices
        }

    train_groups = get_groups(train_indices)
    val_groups = get_groups(val_indices)

    overlap = train_groups.intersection(val_groups)

    print("\nSequence leakage verification:")
    print("Training sequences:", len(train_groups))
    print("Validation sequences:", len(val_groups))
    print("Overlapping sequences:", len(overlap))

    assert len(overlap) == 0, "Data leakage detected!"

    print("Verification successful: no sequence leakage.")


def verify_class_distribution(root_dir, train_indices, val_indices):
    """Verify that all 43 classes exist in both datasets."""

    dataset = GTSRBDataset(root_dir)

    train_counts = {}
    val_counts = {}

    for index in train_indices:
        label = dataset.samples[index][1]
        train_counts[label] = train_counts.get(label, 0) + 1

    for index in val_indices:
        label = dataset.samples[index][1]
        val_counts[label] = val_counts.get(label, 0) + 1

    print("\nClass distribution verification:")

    for class_id in range(43):
        print(
            f"Class {class_id:02d}: "
            f"Train = {train_counts.get(class_id, 0)}, "
            f"Validation = {val_counts.get(class_id, 0)}"
        )

    assert len(train_counts) == 43
    assert len(val_counts) == 43

    print("\nAll 43 classes are represented in both sets.")


def save_dataset_split(
    root_dir,
    train_indices,
    val_indices,
    output_path,
    random_state=42
):
    """Save training and validation assignments as JSON."""

    dataset = GTSRBDataset(root_dir)

    split_data = {
        "random_state": random_state,
        "training": [
            {
                "image": dataset.samples[i][0].relative_to(root_dir).as_posix(),
                "label": dataset.samples[i][1]
            }
            for i in train_indices
        ],
        "validation": [
            {
                "image": dataset.samples[i][0].relative_to(root_dir).as_posix(),
                "label": dataset.samples[i][1]
            }
            for i in val_indices
        ]
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(split_data, file, indent=4)

    print("\nDataset split saved successfully!")
    print("Output:", output_path)
    print("Training samples:", len(split_data["training"]))
    print("Validation samples:", len(split_data["validation"]))


if __name__ == "__main__":

    root = "data/raw/GTSRB/GTSRB/Training"

    # 1. Create the split
    train_indices, val_indices = create_dataset_split(
        root,
        random_state=42
    )

    total = len(train_indices) + len(val_indices)

    print("Dataset split results:")
    print("Total images:", total)
    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))

    print(
        "Training percentage:",
        round(len(train_indices) / total * 100, 2), "%"
    )

    print(
        "Validation percentage:",
        round(len(val_indices) / total * 100, 2), "%"
    )

    # 2. Verify sequence leakage
    verify_no_group_leakage(
        root,
        train_indices,
        val_indices
    )

    # 3. Verify class distribution
    verify_class_distribution(
        root,
        train_indices,
        val_indices
    )

    # 4. Save the split
    save_dataset_split(
        root,
        train_indices,
        val_indices,
        "data/splits/gtsrb_split.json",
        random_state=42
    )
