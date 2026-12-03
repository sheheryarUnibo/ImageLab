
import numpy as np
from PIL import Image


def otsu_threshold(image):
    # Convert uploaded image to grayscale
    gray = image.convert("L")
    pixels = np.array(gray)

    # Calculate histogram
    histogram = np.bincount(
        pixels.ravel(), minlength=256
    )

    total = pixels.size
    total_sum = np.sum(
        np.arange(256) * histogram
    )

    background_sum = 0
    background_weight = 0
    maximum_variance = 0
    best_threshold = 0

    # Find optimal threshold
    for threshold in range(256):

        background_weight += histogram[threshold]

        if background_weight == 0:
            continue

        foreground_weight = total - background_weight

        if foreground_weight == 0:
            break

        background_sum += threshold * histogram[threshold]

        background_mean = background_sum / background_weight
        foreground_mean = (
            total_sum - background_sum
        ) / foreground_weight

        variance = (
            background_weight * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )

        if variance > maximum_variance:
            maximum_variance = variance
            best_threshold = threshold

    # Apply threshold
    binary = (
        pixels > best_threshold
    ).astype(np.uint8) * 255

    result = Image.fromarray(binary)

    return result, best_threshold
