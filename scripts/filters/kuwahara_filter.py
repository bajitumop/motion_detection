import cv2
import numpy as np
from numba import njit


@njit(parallel=True)
def kuwahara_filter(image: cv2.Mat, window_size: int) -> np.ndarray:
    height, width = image.shape
    half_window = window_size // 2
    result = np.zeros_like(image, dtype=np.uint8)

    for y in range(half_window, height - half_window):
        for x in range(half_window, width - half_window):
            min_variance = float('inf')
            best_mean = 0

            regions = [
                (y - half_window, y + 1, x - half_window, x + 1),  # Top-left
                (y - half_window, y + 1, x, x + half_window + 1),  # Top-right
                (y, y + half_window + 1, x - half_window, x + 1),  # Bottom-left
                (y, y + half_window + 1, x, x + half_window + 1)   # Bottom-right
            ]

            for region in regions:
                y_start, y_end, x_start, x_end = region
                sum_pixels = 0.0
                sum_squares = 0.0
                count = 0

                for i in range(y_start, y_end):
                    for j in range(x_start, x_end):
                        pixel = float(image[i, j])
                        sum_pixels += pixel
                        sum_squares += pixel * pixel
                        count += 1

                mean = sum_pixels / count
                variance = (sum_squares / count) - (mean * mean)

                if variance < min_variance:
                    min_variance = variance
                    best_mean = mean

            result[y, x] = int(best_mean)

    return result
