
import numpy as np
from PIL import Image, ImageFilter


def estimate_background(image, sigma=15):
    """
    Gaussian background estimation component.

    This is a preprocessing component, NOT the
    complete Gatos et al. binarization algorithm.

    Uses Pillow instead of OpenCV.
    """

    if isinstance(image, np.ndarray):
        image = Image.fromarray(
            image.astype(np.uint8)
        )

    if image.mode != "L":
        image = image.convert("L")

    background = image.filter(
        ImageFilter.GaussianBlur(radius=sigma)
    )

    return np.array(background, dtype=np.uint8)
