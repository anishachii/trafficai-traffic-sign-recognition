
from PIL import Image, ImageOps


def preprocess_image(image, image_size=224):
    """
    Resize a traffic sign image while preserving its aspect ratio.
    Add padding to produce a square image.
    """

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize while preserving aspect ratio
    image = ImageOps.contain(
        image,
        (image_size, image_size),
        method=Image.Resampling.BILINEAR
    )

    # Create a square canvas with neutral-gray padding
    canvas = Image.new(
        "RGB",
        (image_size, image_size),
        (127, 127, 127)
    )

    # Center the resized image
    x = (image_size - image.width) // 2
    y = (image_size - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas
