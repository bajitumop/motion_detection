import cv2
import numpy as np
from typing import Generator, Optional, Tuple

from frame_providers import FrameProvider


class SDGDMotionDetector:

    def __init__(self,
                 sigma: float = 1.0,
                 threshold: float = 0.1,
                 morph_kernel_size: int = 3,
                 learning_rate: float = 0.01,
                 sdgd_threshold: float = 0.05):
        self.sigma = sigma
        self.threshold = threshold
        self.morph_kernel_size = morph_kernel_size
        self.learning_rate = learning_rate
        self.sdgd_threshold = sdgd_threshold

        self.background_model: Optional[np.ndarray] = None
        self.is_initialized = False

        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size)
        )

        kernel_size = max(3, int(6 * sigma + 1))
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.gaussian_kernel_size = kernel_size

    def process_video(self, frame_provider: FrameProvider) -> Generator[Tuple[cv2.Mat, cv2.Mat], None, None]:
        frame_count = 0

        try:
            while frame_provider.can_read():
                frame = frame_provider.read_next()
                if frame is None:
                    break

                motion_mask = self.process_single_frame(frame)

                frame_count += 1
                print(f"Processed frame {frame_count}: {frame_provider.get_frame_info()}")

                yield frame, motion_mask

        finally:
            frame_provider.release()

    def process_single_frame(self, frame: cv2.Mat) -> cv2.Mat:
        if len(frame.shape) == 3:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_frame = frame.copy()

        if not self.is_initialized:
            self._initialize_background_model(gray_frame)
            return np.zeros_like(gray_frame, dtype=np.uint8)

        F_diff = self._compute_frame_difference(gray_frame)
        F_x = self._threshold_frame(F_diff, self.threshold)
        F_sdgd = self._compute_sdgd_filter(F_diff)
        F_g = self._combine_frames(F_sdgd, F_x)
        F_final = self._apply_morphological_operations(F_g)
        self._update_background_model(gray_frame)

        return F_final

    def _initialize_background_model(self, first_frame: np.ndarray) -> None:
        self.background_model = first_frame.astype(np.float64)
        self.is_initialized = True

    def _compute_frame_difference(self, frame: np.ndarray) -> np.ndarray:
        frame_float = frame.astype(np.float64)
        diff = cv2.absdiff(frame_float, self.background_model)
        return diff

    def _threshold_frame(self, frame: np.ndarray, threshold: float) -> np.ndarray:
        normalized = frame / 255.0
        binary_mask = (normalized > threshold).astype(np.uint8) * 255
        return binary_mask

    def _compute_sdgd_filter(self, image: np.ndarray) -> np.ndarray:
        smoothed = cv2.GaussianBlur(
            image.astype(np.float64),
            (self.gaussian_kernel_size, self.gaussian_kernel_size),
            self.sigma
        )

        A_x, A_y, A_xx, A_yy, A_xy = self._compute_partial_derivatives(smoothed)
        sdgd_result = self._apply_sdgd_formula(A_x, A_y, A_xx, A_yy, A_xy)

        sdgd_normalized = np.abs(sdgd_result)
        sdgd_normalized = (sdgd_normalized - sdgd_normalized.min()) / (
                    sdgd_normalized.max() - sdgd_normalized.min() + 1e-8)

        binary_sdgd = (sdgd_normalized > self.sdgd_threshold).astype(np.uint8) * 255

        return binary_sdgd

    def _compute_partial_derivatives(self, image: np.ndarray) -> Tuple[np.ndarray, ...]:
        A_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        A_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

        A_xx = cv2.Sobel(A_x, cv2.CV_64F, 1, 0, ksize=3)
        A_yy = cv2.Sobel(A_y, cv2.CV_64F, 0, 1, ksize=3)
        A_xy = cv2.Sobel(A_x, cv2.CV_64F, 0, 1, ksize=3)

        return A_x, A_y, A_xx, A_yy, A_xy

    def _apply_sdgd_formula(self, A_x: np.ndarray, A_y: np.ndarray,
                            A_xx: np.ndarray, A_yy: np.ndarray,
                            A_xy: np.ndarray) -> np.ndarray:
        numerator = A_xx * A_x ** 2 + 2 * A_xy * A_x * A_y + A_yy * A_y ** 2
        denominator = A_x ** 2 + A_y ** 2
        denominator = np.where(denominator == 0, 1e-8, denominator)
        sdgd = numerator / denominator

        return sdgd

    def _combine_frames(self, F_sdgd: np.ndarray, F_x: np.ndarray) -> np.ndarray:
        combined = cv2.bitwise_or(F_sdgd, F_x)
        return combined

    def _apply_morphological_operations(self, binary_mask: np.ndarray) -> np.ndarray:
        closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, self.morph_kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self.morph_kernel)
        return opened

    def _update_background_model(self, frame: np.ndarray) -> None:
        frame_float = frame.astype(np.float64)
        self.background_model = (1 - self.learning_rate) * self.background_model + \
                                self.learning_rate * frame_float

    def get_background_model(self) -> Optional[np.ndarray]:
        if self.background_model is not None:
            return self.background_model.astype(np.uint8)
        return None

    def reset_background_model(self) -> None:
        self.background_model = None
        self.is_initialized = False

    def set_parameters(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

                if key == 'sigma':
                    kernel_size = max(3, int(6 * value + 1))
                    if kernel_size % 2 == 0:
                        kernel_size += 1
                    self.gaussian_kernel_size = kernel_size
                elif key == 'morph_kernel_size':
                    self.morph_kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (value, value)
                    )

