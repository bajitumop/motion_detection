import cv2
import numpy as np
from collections import deque

from frame_providers import FrameProvider
from utils.pause import handle_pause
from utils.window_utils import any_window_closed, setup_window, align_windows


def run_borders_statistical_algorithm_1(frame_provider: FrameProvider):
    original_window = setup_window("original")
    result_window = setup_window("result")

    num_training_frames = 200
    accumulation_kernel_size = 5

    # Background model components
    hue_model = None  # Hue Gaussian parameters (mean, std)
    sat_model = None  # Saturation Gaussian parameters
    grad_model = None  # Gradient Magnitude Gaussian parameters
    background_mask = None  # Thresholded background regions

    # Training frame buffers
    training_frames = deque(maxlen=num_training_frames)

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, result_window]):
            break

        frame = frame_provider.read_next()
        if frame is None:
            break

        frame_info = frame_provider.get_frame_info()

        """Process training frames to build the background model."""
        if len(training_frames) < num_training_frames:
            training_frames.append(frame)
            if len(training_frames) == num_training_frames:
                # Initialize statistical map
                statistical_map = np.zeros(frame.shape[:2], dtype=np.float32)
                build_statistical_map(accumulation_kernel_size, training_frames, statistical_map)
                background_mask, hue_model, sat_model, grad_model = adaptive_thresholding(
                    statistical_map,
                    num_training_frames,
                    training_frames)

                cv2.imshow("Background", background_mask)

            continue

        foreground = detect_foreground(frame, background_mask, hue_model, sat_model, grad_model)
        cv2.imshow(original_window, frame)
        cv2.imshow(result_window, foreground)

        align_windows([original_window, result_window])

        cv2.setWindowTitle(original_window, frame_info)


def compute_gradient_magnitude(frame):
    """Compute gradient magnitude using Sobel operators."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(grad_x ** 2 + grad_y ** 2)


def build_statistical_map(accumulation_kernel_size: int, training_frames: deque, statistical_map):
    """Accumulate edge distributions using Gaussian kernels."""
    kernel = cv2.getGaussianKernel(accumulation_kernel_size, 0)
    kernel_2d = kernel * kernel.T

    for frame in training_frames:
        edges = cv2.Canny(frame, 100, 200)
        convolved = cv2.filter2D(edges.astype(np.float32), -1, kernel_2d)
        statistical_map += convolved


def adaptive_thresholding(statistical_map, num_training_frames: int, training_frames):
    """Apply accumulation and motion thresholds to refine the background model."""
    # Accumulation threshold (T = max(statistical_map) / (2/N))
    max_statistical_map = np.max(statistical_map)
    t = max_statistical_map * (num_training_frames / 2)
    print(t)
    _, accumulation_mask = cv2.threshold(statistical_map, t, 255, cv2.THRESH_BINARY)

    # Motion threshold (prune distributions based on spread)
    # Simplified: Assume fixed motion cutoff for demonstration
    motion_mask = cv2.erode(accumulation_mask.astype(np.uint8), None, iterations=2)
    background_mask = motion_mask

    # Update color/gradient models only in background regions
    hsv_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in training_frames]
    grad_frames = [compute_gradient_magnitude(f) for f in training_frames]

    # Compute mean and std for H, S, Gradient Magnitude
    stacked_h = np.stack([hsv[..., 0] for hsv in hsv_frames], axis=2)
    stacked_s = np.stack([hsv[..., 1] for hsv in hsv_frames], axis=2)
    stacked_g = np.stack(grad_frames, axis=2)

    hue_model = (np.mean(stacked_h, axis=2), np.std(stacked_h, axis=2))
    sat_model = (np.mean(stacked_s, axis=2), np.std(stacked_s, axis=2))
    grad_model = (np.mean(stacked_g, axis=2), np.std(stacked_g, axis=2))

    return background_mask, hue_model, sat_model, grad_model


def detect_foreground(frame, background_mask, hue_model, sat_model, grad_model):
    """Detect moving edges in the current frame."""

    # Step 1: Detect edges in the current frame
    edges = cv2.Canny(frame, 100, 200)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grad = compute_gradient_magnitude(frame)

    # Step 2: Identify edges not in background regions
    foreground_mask: np.ndarray = np.zeros_like(edges)
    edge_coordinates = np.argwhere(edges > 0)

    for y, x in edge_coordinates:
        if background_mask[y, x] == 0:
            foreground_mask[y, x] = 255  # Not in background
        else:
            # Check against color/gradient models
            h = hsv[y, x, 0]
            s = hsv[y, x, 1]
            g = grad[y, x]

            h_mean, h_std = hue_model[0][y, x], hue_model[1][y, x]
            s_mean, s_std = sat_model[0][y, x], sat_model[1][y, x]
            g_mean, g_std = grad_model[0][y, x], grad_model[1][y, x]

            # Voting (simplified: check if within 2σ)
            votes = 0
            if abs(h - h_mean) <= 2 * h_std:
                votes += 1
            if abs(s - s_mean) <= 2 * s_std:
                votes += 1
            if abs(g - g_mean) <= 2 * g_std:
                votes += 1

            if votes < 3:  # At least 3/3 votes (rigid for demo)
                foreground_mask[y, x] = 255

    return foreground_mask
