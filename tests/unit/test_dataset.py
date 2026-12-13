
from src.data.dataset import GTSRBDataset


def test_gtsrb_dataset():
    dataset = GTSRBDataset("data/raw/GTSRB/GTSRB/Training")

    assert len(dataset) == 26640

    image, label = dataset[0]

    assert image.mode == "RGB"
    assert image.size == (224, 224)
    assert isinstance(label, int)
    assert 0 <= label <= 42
