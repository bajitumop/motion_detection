import cv2
import numpy as np
from collections import deque

from frame_providers import FrameProvider


class EdgeSegmentMotionDetector:
    def __init__(self, num_training_frames=200, accumulation_kernel_size=5, motion_k=2):
        self.num_training_frames = num_training_frames
        self.accumulation_kernel_size = accumulation_kernel_size
        self.motion_k = motion_k  # For 95% distribution cutoff (k=2 ≈ 95%)

        # Background model components
        self.sm = None  # Statistical Map (accumulated edge distributions)
        self.hue_model = None  # Hue Gaussian parameters (mean, std)
        self.sat_model = None  # Saturation Gaussian parameters
        self.grad_model = None  # Gradient Magnitude Gaussian parameters
        self.background_mask = None  # Thresholded background regions

        # Training frame buffers
        self.training_frames = deque(maxlen=num_training_frames)
        self.is_trained = False

    def _compute_gradient_magnitude(self, frame):
        """Compute gradient magnitude using Sobel operators."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(grad_x ** 2 + grad_y ** 2)

    def _build_statistical_map(self):
        """Accumulate edge distributions using Gaussian kernels."""
        kernel = cv2.getGaussianKernel(self.accumulation_kernel_size, 0)
        kernel_2d = kernel * kernel.T

        for frame in self.training_frames:
            edges = cv2.Canny(frame, 100, 200)
            convolved = cv2.filter2D(edges.astype(np.float32), -1, kernel_2d)
            self.sm += convolved

    def _adaptive_thresholding(self):
        """Apply accumulation and motion thresholds to refine the background model."""
        # Accumulation threshold (T = max(SM) / (2/N))
        max_sm = np.max(self.sm)
        T = max_sm * (self.num_training_frames / 2)
        _, accumulation_mask = cv2.threshold(self.sm, T, 255, cv2.THRESH_BINARY)

        # Motion threshold (prune distributions based on spread)
        # Simplified: Assume fixed motion cutoff for demonstration
        motion_mask = cv2.erode(accumulation_mask.astype(np.uint8), None, iterations=2)
        self.background_mask = motion_mask

        # Update color/gradient models only in background regions
        hsv_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in self.training_frames]
        grad_frames = [self._compute_gradient_magnitude(f) for f in self.training_frames]

        # Compute mean and std for H, S, Gradient Magnitude
        stacked_h = np.stack([hsv[..., 0] for hsv in hsv_frames], axis=2)
        stacked_s = np.stack([hsv[..., 1] for hsv in hsv_frames], axis=2)
        stacked_g = np.stack(grad_frames, axis=2)

        self.hue_model = (np.mean(stacked_h, axis=2), np.std(stacked_h, axis=2))
        self.sat_model = (np.mean(stacked_s, axis=2), np.std(stacked_s, axis=2))
        self.grad_model = (np.mean(stacked_g, axis=2), np.std(stacked_g, axis=2))

    def train_background_model(self, frame):
        """Process training frames to build the background model."""
        if len(self.training_frames) < self.num_training_frames:
            self.training_frames.append(frame)
            if len(self.training_frames) == self.num_training_frames:
                # Initialize statistical map
                self.sm = np.zeros(frame.shape[:2], dtype=np.float32)
                self._build_statistical_map()
                self._adaptive_thresholding()
                self.is_trained = True
            return False
        return True

    def detect_foreground(self, frame):
        """Detect moving edges in the current frame."""
        if not self.is_trained:
            return np.zeros_like(frame)

        # Step 1: Detect edges in the current frame
        edges = cv2.Canny(frame, 100, 200)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grad = self._compute_gradient_magnitude(frame)

        # Step 2: Identify edges not in background regions
        foreground_mask = np.zeros_like(edges)
        edge_coords = np.argwhere(edges > 0)

        for y, x in edge_coords:
            if self.background_mask[y, x] == 0:
                foreground_mask[y, x] = 255  # Not in background
            else:
                # Check against color/gradient models
                h = hsv[y, x, 0]
                s = hsv[y, x, 1]
                g = grad[y, x]

                h_mean, h_std = self.hue_model[0][y, x], self.hue_model[1][y, x]
                s_mean, s_std = self.sat_model[0][y, x], self.sat_model[1][y, x]
                g_mean, g_std = self.grad_model[0][y, x], self.grad_model[1][y, x]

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


def run_borders_statistical_algorithm_by_ds(fp: FrameProvider):
    # Example usage
    cap = cv2.VideoCapture('C:\\Users\\Oleg\\Desktop\\Videos\\Video_example.mp4')
    detector = EdgeSegmentMotionDetector()

    # Training phase
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if detector.train_background_model(frame):
            break

    # Detection phase
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        foreground = detector.detect_foreground(frame)
        cv2.imshow("Original", frame)
        cv2.imshow("Foreground", foreground)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()