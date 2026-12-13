
from PIL import Image

from src.preprocessing.image_preprocessing import preprocess_image


def test_preprocess_image():
    image = Image.new("RGB", (40, 30), color="red")

    processed = preprocess_image(image)

    assert processed.size == (224, 224)
    assert processed.mode == "RGB"


def test_preprocessing_preserves_aspect_ratio():
    image = Image.new("RGB", (40, 20), color="red")

    processed = preprocess_image(image)

    assert processed.size == (224, 224)

    # The red image is centered vertically.
    assert processed.getpixel((112, 112)) == (255, 0, 0)

    # The top padding should be gray.
    assert processed.getpixel((112, 20)) == (127, 127, 127)
