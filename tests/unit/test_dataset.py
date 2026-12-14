
from PIL import Image

from src.data.dataset import GTSRBDataset


def test_gtsrb_dataset(tmp_path):
    # Create a temporary GTSRB-style class directory
    class_dir = tmp_path / "Training" / "00000"
    class_dir.mkdir(parents=True)

    # Create a small sample traffic-sign image
    image_path = class_dir / "00000_00000.png"
    Image.new("RGB", (32, 32), color="red").save(image_path)

    # Create the CSV annotation file
    csv_path = class_dir / "GT-00000.csv"

    with open(csv_path, "w", encoding="utf-8") as file:
        file.write("Filename;ClassId\n")
        file.write("00000_00000.png;0\n")

    # Load the temporary dataset
    dataset = GTSRBDataset(tmp_path / "Training")

    assert len(dataset) == 1

    image, label = dataset[0]

    assert image.mode == "RGB"
    assert image.size == (224, 224)
    assert isinstance(label, int)
    assert 0 <= label <= 42
