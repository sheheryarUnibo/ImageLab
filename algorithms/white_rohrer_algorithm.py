
import numpy as np


def white_rohrer_threshold(
    image,
    horizontal_factor=0.3,
    vertical_factor=0.3,
    bias=0.95
):
    """
    Simplified White–Rohrer-style adaptive thresholding.

    Uses horizontal and vertical running averages.
    This is an educational approximation, not a
    verified reproduction of the original 1983 algorithm.
    """

    if image.ndim != 2:
        raise ValueError("Input must be a grayscale image.")

    if not (0 < horizontal_factor <= 1):
        raise ValueError("horizontal_factor must be between 0 and 1.")

    if not (0 < vertical_factor <= 1):
        raise ValueError("vertical_factor must be between 0 and 1.")

    image = image.astype(np.float64)

    height, width = image.shape

    horizontal = np.zeros_like(image)
    background = np.zeros_like(image)

    # Horizontal running average
    horizontal[:, 0] = image[:, 0]

    for x in range(1, width):
        horizontal[:, x] = (
            horizontal_factor * image[:, x]
            + (1 - horizontal_factor) * horizontal[:, x - 1]
        )

    # Vertical running average
    background[0, :] = horizontal[0, :]

    for y in range(1, height):
        background[y, :] = (
            vertical_factor * horizontal[y, :]
            + (1 - vertical_factor) * background[y - 1, :]
        )

    # Adaptive threshold
    threshold = bias * background

    # Dark foreground = black
    result = np.where(image < threshold, 0, 255)

    return result.astype(np.uint8)

