import cv2
import numpy as np
from skimage.feature import peak_local_max
from scipy.ndimage import sobel

from frame_providers import FrameProvider
from utils.pause import handle_pause
from utils.window_utils import any_window_closed, setup_window, align_windows


class ColorGradientModel:
    def __init__(self, frame_shape):
        self.frame_shape = frame_shape[:2]
        self.n_frames = 0

        self.sum_h = np.zeros(frame_shape[:2], dtype=np.float32)
        self.sum_s = np.zeros_like(self.sum_h)
        self.sum_grad = np.zeros_like(self.sum_h)

        self.sum_h_sq = np.zeros_like(self.sum_h)
        self.sum_s_sq = np.zeros_like(self.sum_h)
        self.sum_grad_sq = np.zeros_like(self.sum_h)

    def update(self, frame):
        """Обновление модели цветовых и градиентных характеристик"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        grad_x = sobel(v, axis=1)
        grad_y = sobel(v, axis=0)
        grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        self.sum_h += h.astype(np.float32)
        self.sum_s += s.astype(np.float32)
        self.sum_grad += grad_magnitude

        self.sum_h_sq += np.square(h.astype(np.float32))
        self.sum_s_sq += np.square(s.astype(np.float32))
        self.sum_grad_sq += np.square(grad_magnitude)

        self.n_frames += 1

    def get_parameters(self):
        """Возвращает параметры Гауссиан (μ и σ) для H, S и градиента"""
        if self.n_frames < 1:
            return None

        mu_h = self.sum_h / self.n_frames
        mu_s = self.sum_s / self.n_frames
        mu_grad = self.sum_grad / self.n_frames

        sigma_h = np.sqrt((self.sum_h_sq / self.n_frames) - np.square(mu_h))
        sigma_s = np.sqrt((self.sum_s_sq / self.n_frames) - np.square(mu_s))
        sigma_grad = np.sqrt((self.sum_grad_sq / self.n_frames) - np.square(mu_grad))

        return mu_h, mu_s, mu_grad, sigma_h, sigma_s, sigma_grad


def calculate_foreground_mask(current_frame, bg_model_params, background_mask, k=2.0):
    """Вычисление маски переднего плана с учетом цвета и градиента"""
    if bg_model_params is None:
        return np.zeros_like(background_mask)

    mu_h, mu_s, mu_grad, sigma_h, sigma_s, sigma_grad = bg_model_params

    hsv = cv2.cvtColor(current_frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    grad_x = sobel(v, axis=1)
    grad_y = sobel(v, axis=0)
    current_grad = np.sqrt(grad_x ** 2 + grad_y ** 2)

    h_diff = np.abs(h - mu_h)
    s_diff = np.abs(s - mu_s)
    grad_diff = np.abs(current_grad - mu_grad)

    h_mask = h_diff <= k * sigma_h
    s_mask = s_diff <= k * sigma_s
    grad_mask = grad_diff <= k * sigma_grad

    combined_mask = h_mask & s_mask & grad_mask

    refined_mask = np.where(combined_mask, 0, 1)
    return refined_mask.astype(np.uint8) * 255


def apply_thresholds(statistical_map, sigma=1.0, v=100, beta=2):
    max_kernel_value = 1 / (sigma * np.sqrt(2 * np.pi))

    t = max_kernel_value / v

    accumulation_thresholded = np.where(statistical_map >= t, statistical_map, 0)

    motion_thresholded = np.zeros_like(accumulation_thresholded)

    centers_coords = peak_local_max(accumulation_thresholded, min_distance=3)

    centers_mask = np.zeros_like(accumulation_thresholded, dtype=bool)
    centers_mask[tuple(centers_coords.T)] = True

    for y, x in centers_coords:
        x_min = max(0, x - 5)
        x_max = min(statistical_map.shape[1], x + 6)
        y_min = max(0, y - 5)
        y_max = min(statistical_map.shape[0], y + 6)

        window = accumulation_thresholded[y_min:y_max, x_min:x_max]
        if window.size == 0:
            continue

        current_sigma = np.std(window)

        cutting_point = current_sigma * beta

        y_win, x_win = window.shape
        y_grid, x_grid = np.ogrid[0:y_win, 0:x_win]
        center_y, center_x = y_win // 2, x_win // 2
        distances = np.sqrt((x_grid - center_x) ** 2 + (y_grid - center_y) ** 2)

        mask = (distances <= cutting_point).astype(np.float32)

        motion_thresholded[y_min:y_max, x_min:x_max] += window * mask

    final_stat_map = cv2.normalize(motion_thresholded, None, 0, 1, cv2.NORM_MINMAX)

    return final_stat_map


def create_gaussian_kernel(neighborhood_radius, sigma=1.0):
    ax = np.arange(-neighborhood_radius, neighborhood_radius + 1, dtype=np.float32)
    x, y = np.meshgrid(ax, ax)

    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel /= np.sqrt(2 * np.pi) * sigma
    k_max = kernel.max()
    return kernel, k_max


def run_borders_statistical_algorithm_from_begin(frame_provider: FrameProvider):
    original_window = setup_window("original")
    sm_window = setup_window("statistical map")
    f_sm_window = setup_window("filtered statistical map")
    final_sm_window = setup_window("final statistical map")
    cur_edges_window = setup_window("current convolved edges")
    mask_window = setup_window("mask")
    eroded_mask_window = setup_window("eroded mask")

    statistical_map = None
    neighborhood_radius = 1
    sigma = 1
    kernel, k_max = create_gaussian_kernel(neighborhood_radius, sigma)
    n = 200
    v = 2 / n
    t = k_max / v
    color_model = None

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, sm_window]):
            break

        frame = frame_provider.read_next()
        if frame is None:
            break

        frame_info = frame_provider.get_frame_info()

        if statistical_map is None:
            height, width = frame.shape[:2]
            statistical_map = np.zeros((height, width), dtype=np.float32)
            color_model = ColorGradientModel(frame.shape)

        color_model.update(frame)

        edges = cv2.Canny(frame, 50, 150)
        convolved_edges = cv2.filter2D((edges / 255).astype(np.float32), -1, kernel)
        statistical_map += convolved_edges

        final_sm = apply_thresholds(statistical_map)

        background_mask = np.where(final_sm > 0, 0, 1) * edges

        bg_params = color_model.get_parameters()
        foreground_mask = calculate_foreground_mask(
            frame, bg_params, background_mask)

        normalized_statistical_map = cv2.normalize(statistical_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        sm_max = statistical_map.max()
        threshold = sm_max / 3
        filtered_statistical_map = np.where(statistical_map < threshold, 0, statistical_map)

        eroded_mask = cv2.erode(foreground_mask, kernel)

        cv2.imshow(original_window, frame)
        cv2.imshow(cur_edges_window, convolved_edges)
        cv2.imshow(sm_window, normalized_statistical_map)
        cv2.imshow(f_sm_window, filtered_statistical_map)
        cv2.imshow(final_sm_window, filtered_statistical_map)
        cv2.imshow(mask_window, foreground_mask)
        cv2.imshow(eroded_mask_window, eroded_mask)

        align_windows([original_window, cur_edges_window, sm_window, f_sm_window,
                       final_sm_window, mask_window, eroded_mask_window])

        cv2.setWindowTitle(original_window, frame_info)

