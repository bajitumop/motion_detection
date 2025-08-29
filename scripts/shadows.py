import cv2
import numpy as np
from typing import Tuple, Optional
import logging

from frame_providers import FrameProvider


class ShadowDetector:

    def __init__(self, frame_provider: FrameProvider, a: float = 0.3,
                 neighborhood_size: int = 3, beta: float = 0.9973,
                 radius: int = 2, morph_kernel_size: int = 3,
                 learning_rate: float = 0.01, bg_subtractor_type: str = 'MOG2'):
        self.frame_provider = frame_provider

        self.a = a
        self.neighborhood_size = neighborhood_size
        self.beta = beta
        self.radius = radius
        self.morph_kernel_size = morph_kernel_size
        self.learning_rate = learning_rate

        bg_type = bg_subtractor_type
        self.bg_subtractor = self._create_background_subtractor(bg_type)

        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morph_kernel_size, self.morph_kernel_size)
        )

        self.background_model = None
        self.frame_gray = None

        self.logger = logging.getLogger(__name__)

    def _create_background_subtractor(self, bg_type: str):
        if bg_type == 'MOG2':
            return cv2.createBackgroundSubtractorMOG2(
                detectShadows=False,
                varThreshold=50
            )
        elif bg_type == 'KNN':
            return cv2.createBackgroundSubtractorKNN(detectShadows=False)
        else:
            raise ValueError(f"Unsupported background subtractor type: {bg_type}")

    def _morphological_preprocessing(self, fg_mask: np.ndarray) -> np.ndarray:
        opened = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.morph_kernel)
        return opened

    def _brightness_filter(self, fg_mask: np.ndarray, frame_gray: np.ndarray) -> np.ndarray:
        if self.background_model is None:
            return fg_mask

        darker_than_bg = frame_gray <= self.background_model

        filtered_mask = fg_mask.copy()
        filtered_mask[fg_mask > 0] = filtered_mask[fg_mask > 0] & darker_than_bg[fg_mask > 0]

        return filtered_mask

    def _get_neighborhood(self, y: int, x: int, frame_gray: np.ndarray,
                          bg_model: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        half_size = self.neighborhood_size // 2
        h, w = frame_gray.shape

        y_min = max(0, y - half_size)
        y_max = min(h, y + half_size + 1)
        x_min = max(0, x - half_size)
        x_max = min(w, x + half_size + 1)

        current_patch = frame_gray[y_min:y_max, x_min:x_max]
        bg_patch = bg_model[y_min:y_max, x_min:x_max]

        return current_patch.flatten(), bg_patch.flatten()

    def _calculate_shadow_statistics(self, current_neighborhood: np.ndarray,
                                     bg_neighborhood: np.ndarray) -> Tuple[float, float]:
        bg_neighborhood = np.maximum(bg_neighborhood, 1e-6)

        G = current_neighborhood.astype(np.float32) / bg_neighborhood.astype(np.float32)

        mu_G = np.mean(G)

        sigma_G = np.std(G)

        n = len(G)
        if n <= 1:
            sigma_delta = 0.0
        else:
            sigma_delta = np.sqrt((1.0 / (n * n)) * ((n - 1) ** 2 * sigma_G ** 2 +
                                                     np.sum([sigma_G ** 2 for _ in range(n - 1)])))

        return mu_G, sigma_delta

    def _is_shadow_pixel(self, y: int, x: int, frame_gray: np.ndarray,
                         bg_model: np.ndarray) -> bool:
        current_neighborhood, bg_neighborhood = self._get_neighborhood(
            y, x, frame_gray, bg_model
        )

        mu_G, sigma_delta = self._calculate_shadow_statistics(
            current_neighborhood, bg_neighborhood
        )

        bg_val = max(bg_model[y, x], 1e-6)
        G_x = frame_gray[y, x].astype(np.float32) / bg_val

        delta_x = G_x - mu_G

        threshold = 3.0 * sigma_delta

        if abs(delta_x) >= threshold:
            return False

        return self._check_neighborhood_shadow(y, x, frame_gray, bg_model)

    def _check_neighborhood_shadow(self, center_y: int, center_x: int,
                                   frame_gray: np.ndarray, bg_model: np.ndarray) -> bool:
        h, w = frame_gray.shape
        shadow_count = 0
        total_count = 0

        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                if dx * dx + dy * dy > self.radius * self.radius:
                    continue

                ny, nx = center_y + dy, center_x + dx

                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue

                total_count += 1

                bg_val = max(bg_model[ny, nx], 1e-6)
                current_val = frame_gray[ny, nx]

                if current_val < bg_val * 0.8:
                    shadow_count += 1

        return shadow_count >= total_count // 2 if total_count > 0 else False

    def _statistical_shadow_analysis(self, fg_mask: np.ndarray,
                                     frame_gray: np.ndarray) -> np.ndarray:
        if self.background_model is None:
            return np.zeros_like(fg_mask)

        shadow_mask = np.zeros_like(fg_mask, dtype=np.uint8)
        h, w = frame_gray.shape

        fg_pixels = np.where(fg_mask > 0)

        for i in range(len(fg_pixels[0])):
            y, x = fg_pixels[0][i], fg_pixels[1][i]

            if self._is_shadow_pixel(y, x, frame_gray, self.background_model):
                shadow_mask[y, x] = 255

        return shadow_mask

    def _morphological_postprocessing(self, shadow_mask: np.ndarray) -> np.ndarray:
        processed = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, self.morph_kernel)

        processed = cv2.dilate(processed, self.morph_kernel, iterations=1)

        return processed

    def process_frame(self, frame: cv2.Mat) -> Tuple[np.ndarray, np.ndarray]:
        if len(frame.shape) == 3:
            self.frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            self.frame_gray = frame.copy()

        fg_mask = self.bg_subtractor.apply(self.frame_gray, learningRate=self.learning_rate)

        self.background_model = self.bg_subtractor.getBackgroundImage()
        if self.background_model is not None and len(self.background_model.shape) == 3:
            self.background_model = cv2.cvtColor(self.background_model, cv2.COLOR_BGR2GRAY)

        processed_fg_mask = self._morphological_preprocessing(fg_mask)
        processed_fg_mask = self._brightness_filter(processed_fg_mask, self.frame_gray)

        shadow_mask = self._statistical_shadow_analysis(processed_fg_mask, self.frame_gray)

        shadow_mask = self._morphological_postprocessing(shadow_mask)

        cleaned_foreground = processed_fg_mask.copy()
        cleaned_foreground[shadow_mask > 0] = 0

        return shadow_mask, cleaned_foreground

    def run(self, visualize: bool = False) -> None:
        self.logger.info("Starting video sequence processing")

        frame_count = 0

        try:
            while self.frame_provider.can_read():
                frame = self.frame_provider.read_next()
                if frame is None:
                    break

                shadow_mask, cleaned_foreground = self.process_frame(frame)

                frame_count += 1

                if visualize:
                    self._visualize_results(frame, shadow_mask, cleaned_foreground, frame_count)

                if frame_count % 100 == 0:
                    self.logger.info(f"Processed frames: {frame_count}")

        except Exception as e:
            self.logger.error(f"Error processing frame {frame_count}: {str(e)}")
            raise
        finally:
            self.frame_provider.release()

        self.logger.info(f"Processing completed. Total frames: {frame_count}")

    def _visualize_results(self, frame: np.ndarray, shadow_mask: np.ndarray,
                           cleaned_foreground: np.ndarray, frame_num: int) -> None:
        h, w = frame.shape[:2]

        display_frame = frame.copy()

        shadow_overlay = np.zeros_like(display_frame)
        shadow_overlay[:, :, 2] = shadow_mask
        display_frame = cv2.addWeighted(display_frame, 0.7, shadow_overlay, 0.3, 0)

        fg_overlay = np.zeros_like(display_frame)
        fg_overlay[:, :, 1] = cleaned_foreground
        display_frame = cv2.addWeighted(display_frame, 0.7, fg_overlay, 0.3, 0)

        cv2.imshow('Shadow Detection Results', display_frame)
        cv2.imshow('Shadow Mask', shadow_mask)
        cv2.imshow('Cleaned Foreground', cleaned_foreground)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            return
        elif key == 32:
            cv2.waitKey(0)

    def evaluate_performance(self) -> dict:
        if not hasattr(self.frame_provider, 'get_ground_truth'):
            self.logger.warning("Ground truth not available for performance evaluation")
            return {}

        tp, tn, fp, fn = 0, 0, 0, 0
        frame_count = 0

        while self.frame_provider.can_read():
            frame = self.frame_provider.read_next()
            if frame is None:
                break

            shadow_mask, _ = self.process_frame(frame)

            try:
                gt_mask = self.frame_provider.get_ground_truth()
                if gt_mask is not None:
                    pred_binary = (shadow_mask > 127).astype(np.uint8)
                    gt_binary = (gt_mask > 127).astype(np.uint8)

                    tp += np.sum((pred_binary == 1) & (gt_binary == 1))
                    tn += np.sum((pred_binary == 0) & (gt_binary == 0))
                    fp += np.sum((pred_binary == 1) & (gt_binary == 0))
                    fn += np.sum((pred_binary == 0) & (gt_binary == 1))
            except:
                pass

            frame_count += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': accuracy,
            'frames_processed': frame_count
        }

        self.logger.info(f"Performance metrics: {metrics}")
        return metrics

