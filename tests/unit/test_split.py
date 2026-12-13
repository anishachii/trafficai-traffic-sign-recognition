
import json
from pathlib import Path


SPLIT_PATH = Path("data/splits/gtsrb_split.json")


def load_split():
    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_sequence_id(sample):
    image_path = Path(sample["image"])

    return (
        image_path.parent.name
        + "_"
        + image_path.stem.split("_")[0]
    )


def test_split_file_exists():
    assert SPLIT_PATH.exists()


def test_split_sample_counts():
    data = load_split()

    assert len(data["training"]) == 21270
    assert len(data["validation"]) == 5370


def test_all_classes_are_present():
    data = load_split()

    train_classes = {sample["label"] for sample in data["training"]}
    val_classes = {sample["label"] for sample in data["validation"]}

    assert train_classes == set(range(43))
    assert val_classes == set(range(43))


def test_no_sequence_leakage():
    data = load_split()

    train_groups = {
        get_sequence_id(sample)
        for sample in data["training"]
    }

    val_groups = {
        get_sequence_id(sample)
        for sample in data["validation"]
    }

    assert train_groups.isdisjoint(val_groups)


def test_random_state():
    data = load_split()

    assert data["random_state"] == 42
