
import numpy as np


def singh_threshold(image, window_size=15, k=0.06):
    """
    Singh-style local thresholding implementation.
    Uses NumPy only; no OpenCV or SciPy required.
    Input: grayscale image.
    Output: binary image (black foreground).
    """

    if image.ndim != 2:
        raise ValueError("Input must be a grayscale image.")

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number.")

    I = image.astype(np.float64) / 255.0

    pad = window_size // 2

    padded = np.pad(
        I,
        ((pad, pad), (pad, pad)),
        mode="reflect"
    )

    integral = np.pad(
        padded.cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0)),
        mode="constant"
    )

    window_sum = (
        integral[window_size:, window_size:]
        - integral[:-window_size, window_size:]
        - integral[window_size:, :-window_size]
        + integral[:-window_size, :-window_size]
    )

    local_mean = window_sum / (window_size ** 2)

    delta = I - local_mean
    denominator = np.maximum(1.0 - delta, 1e-10)

    threshold = local_mean * (
        1 + k * (delta / denominator - 1)
    )

    threshold = np.clip(threshold, 0, 1)

    binary = np.where(I <= threshold, 0, 255)

    return binary.astype(np.uint8)
