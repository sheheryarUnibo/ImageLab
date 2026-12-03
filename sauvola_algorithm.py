
import numpy as np
from PIL import Image


def sauvola_threshold(image, window_size=15, k=0.2, R=128):

    # Convert uploaded image to grayscale
    gray = image.convert("L")
    pixels = np.array(gray, dtype=np.float64)

    radius = window_size // 2

    # Pad image boundaries
    padded = np.pad(
        pixels,
        radius,
        mode="reflect"
    )

    # Calculate local mean and standard deviation
    local_mean = np.zeros_like(pixels)
    local_std = np.zeros_like(pixels)

    for i in range(pixels.shape[0]):
        for j in range(pixels.shape[1]):

            region = padded[
                i:i + window_size,
                j:j + window_size
            ]

            local_mean[i, j] = np.mean(region)
            local_std[i, j] = np.std(region)

    # Calculate Sauvola threshold
    threshold = local_mean * (
        1 + k * (local_std / R - 1)
    )

    # Apply threshold
    binary = (
        pixels > threshold
    ).astype(np.uint8) * 255

    result = Image.fromarray(binary)

    return result, float(np.mean(threshold))
