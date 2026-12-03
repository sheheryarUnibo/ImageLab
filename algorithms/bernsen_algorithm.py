
import numpy as np
from PIL import Image


def bernsen_threshold(image, window_size=15, contrast_threshold=15):

    # Convert uploaded image to grayscale
    gray = image.convert("L")
    pixels = np.array(gray)

    radius = window_size // 2

    # Pad image boundaries
    padded = np.pad(
        pixels,
        radius,
        mode="reflect"
    )

    # Prepare output
    binary = np.zeros_like(pixels, dtype=np.uint8)

    # Bernsen thresholding
    for i in range(pixels.shape[0]):
        for j in range(pixels.shape[1]):

            region = padded[
                i:i + window_size,
                j:j + window_size
            ]

            local_min = np.min(region)
            local_max = np.max(region)

            local_contrast = local_max - local_min
            local_threshold = (local_min + local_max) / 2

            if local_contrast >= contrast_threshold:

                if pixels[i, j] > local_threshold:
                    binary[i, j] = 255
                else:
                    binary[i, j] = 0

            else:
                # Low-contrast region: classify as background
                binary[i, j] = 255

    result = Image.fromarray(binary)

    return result
