import cv2
import numpy as np
import time
from typing import List, Tuple

from frame_providers import FrameProvider


class ContrastEnhancer:

    def __init__(self, frame_provider: FrameProvider, n: int = 3, kernel_shape: str = 'ellipse'):
        self.frame_provider = frame_provider
        self.n = max(1, min(n, 5))
        self.kernel_shape = kernel_shape
        self.processed_frames = []
        self.processing_times = []

        self.kernel_n = self._create_structuring_element(self.n, kernel_shape)
        self.kernel_1 = self._create_structuring_element(1, kernel_shape)

        print(f"Initialized ContrastEnhancer with parameters:")
        print(f"  - Structuring element size: {self.n}")
        print(f"  - Structuring element shape: {kernel_shape}")

    def _create_structuring_element(self, size: int, shape: str) -> np.ndarray:
        if shape == 'ellipse':
            return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        elif shape == 'rect':
            return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        elif shape == 'cross':
            return cv2.getStructuringElement(cv2.MORPH_CROSS, (size, size))
        else:
            raise ValueError(f"Unsupported structuring element shape: {shape}")

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        return gray.astype(np.float32)

    def _erosion(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return cv2.erode(image, kernel, iterations=1)

    def _dilation(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return cv2.dilate(image, kernel, iterations=1)

    def _opening_by_reconstruction(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        eroded = self._erosion(image, kernel)

        marker = eroded.copy()
        mask = image.copy()

        max_iterations = 100
        iteration = 0

        while iteration < max_iterations:
            prev_marker = marker.copy()

            dilated = self._dilation(marker, kernel)

            marker = np.minimum(dilated, mask)

            if np.allclose(marker, prev_marker, atol=1e-6):
                break

            iteration += 1

        return marker

    def _compute_background_constant(self, reconstructed_opening: np.ndarray) -> np.ndarray:
        return self._erosion(reconstructed_opening, self.kernel_1)

    def _compute_scaling_coefficient(self, background_constant: np.ndarray) -> np.ndarray:
        return (255.0 - background_constant) / np.log(256.0)

    def _apply_contrast_enhancement(self, image: np.ndarray, k_coeff: np.ndarray,
                                    background_constant: np.ndarray) -> np.ndarray:
        log_image = np.log(image + 1e-8)

        enhanced = k_coeff * log_image + background_constant

        enhanced = np.clip(enhanced, 0, 255)

        return enhanced.astype(np.uint8)

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        prepared_image = self._prepare_image(image)

        reconstructed_opening = self._opening_by_reconstruction(prepared_image, self.kernel_n)

        background_constant = self._compute_background_constant(reconstructed_opening)

        k_coeff = self._compute_scaling_coefficient(background_constant)

        enhanced = self._apply_contrast_enhancement(prepared_image, k_coeff, background_constant)

        return enhanced

    def enhance_color_image(self, color_image: np.ndarray) -> np.ndarray:
        if len(color_image.shape) == 3:
            channels = cv2.split(color_image)
            enhanced_channels = []

            for channel in channels:
                enhanced_channel = self.enhance_contrast(channel)
                enhanced_channels.append(enhanced_channel)

            return cv2.merge(enhanced_channels)
        else:
            return self.enhance_contrast(color_image)

    def process_frames(self, display_results: bool = True, save_results: bool = False,
                       output_dir: str = "output") -> List[Tuple[np.ndarray, np.ndarray]]:
        if save_results:
            import os
            os.makedirs(output_dir, exist_ok=True)

        frame_count = 0
        results = []

        print("Starting frame processing...")

        while self.frame_provider.can_read():
            try:
                frame = self.frame_provider.read_next()
                if frame is None:
                    break

                frame_info = self.frame_provider.get_frame_info()

                start_time = time.time()

                if len(frame.shape) == 3:
                    enhanced_frame = self.enhance_color_image(frame)
                else:
                    enhanced_frame = self.enhance_contrast(frame)

                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)

                results.append((frame.copy(), enhanced_frame.copy()))
                self.processed_frames.append(enhanced_frame)

                frame_count += 1
                print(f"Processed frame {frame_count}: {frame_info} (time: {processing_time:.3f}s)")

                if display_results:
                    self._display_comparison(frame, enhanced_frame, frame_count)

                if save_results:
                    original_path = f"{output_dir}/original_frame_{frame_count:04d}.jpg"
                    enhanced_path = f"{output_dir}/enhanced_frame_{frame_count:04d}.jpg"
                    cv2.imwrite(original_path, frame)
                    cv2.imwrite(enhanced_path, enhanced_frame)

                if display_results and cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Processing interrupted by user")
                    break

            except Exception as e:
                print(f"Error processing frame {frame_count + 1}: {e}")
                continue

        self.frame_provider.release()
        if display_results:
            cv2.destroyAllWindows()

        self._print_statistics(frame_count)

        return results

    def _display_comparison(self, original: np.ndarray, enhanced: np.ndarray, frame_num: int):
        height = 400

        if len(original.shape) == 3:
            orig_resized = cv2.resize(original, (int(original.shape[1] * height / original.shape[0]), height))
            enh_resized = cv2.resize(enhanced, (int(enhanced.shape[1] * height / enhanced.shape[0]), height))
        else:
            orig_resized = cv2.resize(original, (int(original.shape[1] * height / original.shape[0]), height))
            enh_resized = cv2.resize(enhanced, (int(enhanced.shape[1] * height / enhanced.shape[0]), height))

        comparison = np.hstack([orig_resized, enh_resized])

        cv2.putText(comparison, f"Original (Frame {frame_num})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, f"Enhanced (Frame {frame_num})", (orig_resized.shape[1] + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Contrast Enhancement Comparison (Press 'q' to quit)", comparison)

    def _print_statistics(self, frame_count: int):
        if self.processing_times:
            avg_time = np.mean(self.processing_times)
            total_time = np.sum(self.processing_times)
            fps = frame_count / total_time if total_time > 0 else 0

            print(f"\n=== Processing Statistics ===")
            print(f"Total frames processed: {frame_count}")
            print(f"Total processing time: {total_time:.2f} sec")
            print(f"Average time per frame: {avg_time:.3f} sec")
            print(f"Processing speed: {fps:.2f} FPS")
            print(f"Algorithm parameters: n={self.n}, kernel_shape={self.kernel_shape}")

    def get_results(self) -> List[np.ndarray]:
        return self.processed_frames.copy()

    def get_processing_times(self) -> List[float]:
        return self.processing_times.copy()

