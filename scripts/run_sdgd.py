import cv2
import numpy as np
from typing import Tuple

from statistics import Statistics
from utils.pause import handle_pause
from utils.window_utils import any_window_closed, align_windows, setup_window


def run_sdgd(frame_provider):
    original_window = setup_window('original')
    diff_window = setup_window('diff')
    threshold_diff_window = setup_window('threshold diff')
    mask_window = setup_window('mask')
    sum_window = setup_window('sum')

    counter = 0
    statistics = Statistics()
    current_frame = None
    mask: np.ndarray = np.array([])
    background_model = None

    d_gx, d_gy, d_gxx, d_gyy, d_gxy = get_kernels(5, 0, 1, 3)
    buffer: np.ndarray = np.array([])

    while frame_provider.can_read():
        handle_pause()

        if any_window_closed([original_window, diff_window, threshold_diff_window, mask_window, sum_window]):
            break

        previous_frame = current_frame
        current_frame = frame_provider.read_next()
        if previous_frame is None:
            continue

        height, width = current_frame.shape[:2]

        if mask.shape[0] == 0:
            mask = np.zeros((height, width), dtype=np.uint8)
        if buffer.shape[0] == 0:
            buffer = np.zeros((height, width), dtype=np.float64)
        if background_model is None:
            background_model = current_frame.copy()

        diff = cv2.subtract(current_frame, previous_frame)
        frame_for_sdgd = diff

        a_x = convolution_for_images(frame_for_sdgd, d_gx)
        a_y = convolution_for_images(frame_for_sdgd, d_gy)
        a_xx = convolution_for_images(frame_for_sdgd, d_gxx)
        a_yy = convolution_for_images(frame_for_sdgd, d_gyy)
        a_xy = convolution_for_images(frame_for_sdgd, d_gxy)

        max_val = 0
        min_val = 0

        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                denominator = a_x[i, j] * a_x[i, j] + a_y[i, j] * a_y[i, j]
                if denominator == 0:
                    value = 0
                else:
                    value = (a_xx[i, j] * a_x[i, j] * a_x[i, j] +
                             2 * a_xy[i, j] * a_x[i, j] * a_y[i, j] +
                             a_yy[i, j] * a_y[i, j] * a_y[i, j]) / denominator

                if value > max_val:
                    max_val = value
                if value < min_val:
                    min_val = value

                buffer[i, j] = value

        scale = max(abs(max_val), abs(max_val))

        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                mask[i, j] = 255 if (buffer[i, j] / scale > 0.1) else 0

        _, threshold_diff = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

        sum_img = cv2.add(threshold_diff, mask)

        frame_info = frame_provider.get_frame_info()
        cv2.imshow(original_window, current_frame)
        cv2.setWindowTitle(original_window, frame_info)

        cv2.imshow(diff_window, diff)
        cv2.imshow(threshold_diff_window, threshold_diff)
        cv2.imshow(mask_window, mask)
        cv2.imshow(sum_window, sum_img)

        align_windows([original_window, diff_window, threshold_diff_window, mask_window, sum_window])

        ground_truth_frame = frame_provider.get_ground_truth()
        if ground_truth_frame is not None:
            statistics.add_frame(ground_truth_frame, mask)

        counter += 1
    frame_provider.release()


def get_kernels(gd_size: int, mu: float, sigma: float, sigma_width: float = 3) -> Tuple[np.ndarray, ...]:
    d_gx = compute_gauss_dx2(gd_size, mu, sigma, sigma_width)
    d_gy = transpose(d_gx)
    d_gxx = convolution(d_gx, d_gx)
    d_gyy = transpose(d_gxx)
    d_gxy = convolution(d_gx, d_gy)
    return (
        normalize(d_gx),
        normalize(d_gy),
        normalize(d_gxx),
        normalize(d_gyy),
        normalize(d_gxy)
    )


def compute_gauss_dx2(size: int, mu: float, sigma: float, sigma_width: float) -> np.ndarray:
    sigma_width = np.ceil(sigma_width * sigma)
    x = np.linspace(-sigma_width, sigma_width, size)

    gaussian = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    gaussian /= np.sum(gaussian)

    gauss_kernel_1d = (mu - x) * gaussian / (sigma ** 2)
    sum_gauss_kernel_1d = np.sum(gauss_kernel_1d * (mu - x))
    gauss_kernel_1d /= sum_gauss_kernel_1d

    gauss_kernel_2d = np.outer(gaussian, gauss_kernel_1d)
    return gauss_kernel_2d


def transpose(matrix: np.ndarray) -> np.ndarray:
    return matrix.T


def convolution(left: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 == 0:
        raise ValueError("Kernel must be square with odd dimensions")

    padding = kernel.shape[0] // 2
    kernel = reflection(kernel)

    height, width = left.shape
    result: np.ndarray = np.zeros_like(left)

    for i in range(height):
        for j in range(width):
            total = 0.0
            for ii in range(max(0, i - padding), min(height, i + padding + 1)):
                for jj in range(max(0, j - padding), min(width, j + padding + 1)):
                    kernel_i = ii - (i - padding)
                    kernel_j = jj - (j - padding)
                    total += left[ii, jj] * kernel[kernel_i, kernel_j]
            result[i, j] = total

    return result


def convolution_for_images(left: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(left, -1, kernel, borderType=cv2.BORDER_CONSTANT)


def convolution_for_images_old(left: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if kernel.shape[0] != kernel.shape[1] or kernel.shape[0] % 2 == 0:
        raise ValueError("Kernel must be square with odd dimensions")

    padding = kernel.shape[0] // 2
    kernel = reflection(kernel)

    if len(left.shape) == 3:  # If image has channels
        left = left[:, :, 0]  # Take first channel only

    height, width = left.shape
    result: np.ndarray = np.zeros_like(left, dtype=np.float64)

    for i in range(height):
        for j in range(width):
            total = 0.0
            for ii in range(max(0, i - padding), min(height, i + padding + 1)):
                for jj in range(max(0, j - padding), min(width, j + padding + 1)):
                    kernel_i = ii - (i - padding)
                    kernel_j = jj - (j - padding)
                    total += left[ii, jj] * kernel[kernel_i, kernel_j]
            result[i, j] = total

    return result


def reflection(matrix: np.ndarray) -> np.ndarray:
    return matrix[::-1, ::-1]


def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix  # As in original code, normalization is commented out
    # sum_val = np.sum(matrix)
    # return matrix / sum_val if sum_val != 0 else matrix
