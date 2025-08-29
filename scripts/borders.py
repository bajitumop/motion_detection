import numpy as np
import cv2
from typing import Dict, Tuple, Optional
from scipy.ndimage import gaussian_filter
from frame_providers import FrameProvider


class BackgroundModel:

    def __init__(self, height: int, width: int):
        self.height = height
        self.width = width
        self.statistical_map = np.zeros((height, width), dtype=np.float32)
        self.valid_regions = np.zeros((height, width), dtype=bool)
        self.gaussian_models = {
            'hue_mean': np.zeros((height, width), dtype=np.float32),
            'hue_std': np.ones((height, width), dtype=np.float32),
            'saturation_mean': np.zeros((height, width), dtype=np.float32),
            'saturation_std': np.ones((height, width), dtype=np.float32),
            'gradient_mean': np.zeros((height, width), dtype=np.float32),
            'gradient_std': np.ones((height, width), dtype=np.float32)
        }


class EdgeBasedMotionDetector:

    def __init__(self, frame_provider: FrameProvider, kernel_width: float = 5.0,
                 initialization_frames: int = 50, k_sigma: float = 2.0,
                 voting_threshold: float = 0.7, gaussian_std_factor: float = 2.0,
                 canny_low: int = 50, canny_high: int = 150):
        self.frame_provider = frame_provider

        self.kernel_width = kernel_width
        self.initialization_frames = initialization_frames
        self.k_sigma = k_sigma
        self.voting_threshold = voting_threshold
        self.gaussian_std_factor = gaussian_std_factor

        self.canny_low = canny_low
        self.canny_high = canny_high

        self.background_model: Optional[BackgroundModel] = None
        self.frame_buffer = []
        self.is_initialized = False
        self.frame_count = 0

    def extract_edges(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)
        return edges.astype(np.float32) / 255.0

    def kernel_density_estimation(self, pixel_pos: Tuple[int, int], edges: np.ndarray) -> float:
        y, x = pixel_pos
        h = self.kernel_width

        kernel_size = int(3 * h)
        y_min = max(0, y - kernel_size)
        y_max = min(edges.shape[0], y + kernel_size + 1)
        x_min = max(0, x - kernel_size)
        x_max = min(edges.shape[1], x + kernel_size + 1)

        yy, xx = np.meshgrid(np.arange(y_min, y_max), np.arange(x_min, x_max), indexing='ij')

        distances_sq = (yy - y) ** 2 + (xx - x) ** 2

        kernel_values = (1.0 / (np.sqrt(2 * np.pi) * h)) * np.exp(-distances_sq / (2 * h ** 2))

        edge_region = edges[y_min:y_max, x_min:x_max]
        density = np.sum(kernel_values * edge_region)

        return density

    def build_statistical_map(self, edge_frames: list) -> np.ndarray:
        height, width = edge_frames[0].shape
        statistical_map = np.zeros((height, width), dtype=np.float32)

        for edges in edge_frames:
            blurred = gaussian_filter(edges, sigma=self.kernel_width)
            statistical_map += blurred

        return statistical_map

    def apply_adaptive_thresholding(self, statistical_map: np.ndarray) -> np.ndarray:
        min_speed = 2.0 / self.initialization_frames

        max_value = np.max(statistical_map)
        overlay_threshold = max_value / min_speed if min_speed > 0 else max_value * 0.1

        valid_regions = statistical_map > overlay_threshold

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        valid_regions = cv2.morphologyEx(valid_regions.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        valid_regions = cv2.morphologyEx(valid_regions, cv2.MORPH_CLOSE, kernel)

        return valid_regions.astype(bool)

    def compute_gradient_magnitude(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        return gradient_magnitude.astype(np.float32)

    def create_gaussian_models(self, frames: list, valid_regions: np.ndarray) -> Dict:
        height, width = valid_regions.shape

        models = {
            'hue_mean': np.zeros((height, width), dtype=np.float32),
            'hue_std': np.ones((height, width), dtype=np.float32),
            'saturation_mean': np.zeros((height, width), dtype=np.float32),
            'saturation_std': np.ones((height, width), dtype=np.float32),
            'gradient_mean': np.zeros((height, width), dtype=np.float32),
            'gradient_std': np.ones((height, width), dtype=np.float32)
        }

        if len(frames) == 0:
            return models

        valid_pixels = np.where(valid_regions)

        if len(valid_pixels[0]) == 0:
            return models

        for i, j in zip(valid_pixels[0], valid_pixels[1]):
            hue_values = []
            sat_values = []
            grad_values = []

            for frame in frames:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hue_values.append(hsv[i, j, 0])
                sat_values.append(hsv[i, j, 1])

                grad_mag = self.compute_gradient_magnitude(frame)
                grad_values.append(grad_mag[i, j])

            if len(hue_values) > 1:
                models['hue_mean'][i, j] = np.mean(hue_values)
                models['hue_std'][i, j] = max(np.std(hue_values), 1.0)

                models['saturation_mean'][i, j] = np.mean(sat_values)
                models['saturation_std'][i, j] = max(np.std(sat_values), 1.0)

                models['gradient_mean'][i, j] = np.mean(grad_values)
                models['gradient_std'][i, j] = max(np.std(grad_values), 1.0)

        return models

    def voting_system(self, frame: np.ndarray, edges: np.ndarray) -> np.ndarray:
        if self.background_model is None:
            return edges

        height, width = edges.shape
        moving_mask = np.zeros((height, width), dtype=np.uint8)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gradient_magnitude = self.compute_gradient_magnitude(frame)

        edge_pixels = np.where(edges > 0.5)

        for i, j in zip(edge_pixels[0], edge_pixels[1]):
            if not self.background_model.valid_regions[i, j]:
                moving_mask[i, j] = 255
                continue

            votes = 0
            total_votes = 0

            hue_diff = abs(float(hsv[i, j, 0]) - self.background_model.gaussian_models['hue_mean'][i, j])
            hue_threshold = self.gaussian_std_factor * self.background_model.gaussian_models['hue_std'][i, j]
            if hue_diff <= hue_threshold:
                votes += 1
            total_votes += 1

            sat_diff = abs(float(hsv[i, j, 1]) - self.background_model.gaussian_models['saturation_mean'][i, j])
            sat_threshold = self.gaussian_std_factor * self.background_model.gaussian_models['saturation_std'][i, j]
            if sat_diff <= sat_threshold:
                votes += 1
            total_votes += 1

            grad_diff = abs(gradient_magnitude[i, j] - self.background_model.gaussian_models['gradient_mean'][i, j])
            grad_threshold = self.gaussian_std_factor * self.background_model.gaussian_models['gradient_std'][i, j]
            if grad_diff <= grad_threshold:
                votes += 1
            total_votes += 1

            vote_ratio = votes / total_votes if total_votes > 0 else 0
            if vote_ratio < self.voting_threshold:
                moving_mask[i, j] = 255

        return moving_mask

    def initialize_background_model(self):
        print(f"Initializing background model using {self.initialization_frames} frames...")

        initialization_frames = []
        edge_frames = []

        frame_count = 0
        while self.frame_provider.can_read() and frame_count < self.initialization_frames:
            frame = self.frame_provider.read_next()
            if frame is None:
                break

            initialization_frames.append(frame.copy())
            edges = self.extract_edges(frame)
            edge_frames.append(edges)

            frame_count += 1
            if frame_count % 10 == 0:
                print(f"  Processed {frame_count} frames...")

        if len(initialization_frames) == 0:
            raise RuntimeError("Failed to get frames for initialization")

        height, width = initialization_frames[0].shape[:2]
        self.background_model = BackgroundModel(height, width)

        print("Building statistical map...")
        self.background_model.statistical_map = self.build_statistical_map(edge_frames)

        print("Applying adaptive thresholding...")
        self.background_model.valid_regions = self.apply_adaptive_thresholding(
            self.background_model.statistical_map
        )

        print("Creating Gaussian models...")
        self.background_model.gaussian_models = self.create_gaussian_models(
            initialization_frames, self.background_model.valid_regions
        )

        self.is_initialized = True
        print("Initialization completed!")

    def detect_moving_objects(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_initialized:
            raise RuntimeError("Background model is not initialized")

        edges = self.extract_edges(frame)

        moving_mask = self.voting_system(frame, edges)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        moving_mask = cv2.morphologyEx(moving_mask, cv2.MORPH_CLOSE, kernel)
        moving_mask = cv2.morphologyEx(moving_mask, cv2.MORPH_OPEN, kernel)

        return moving_mask

    def process_video(self) -> None:
        try:
            if not self.is_initialized:
                self.initialize_background_model()

            print("Starting video processing...")

            while self.frame_provider.can_read():
                frame = self.frame_provider.read_next()
                if frame is None:
                    break

                moving_mask = self.detect_moving_objects(frame)

                self._visualize_results(frame, moving_mask)

                self.frame_count += 1

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            print("Processing interrupted by user")
        finally:
            self.cleanup()

    def _visualize_results(self, frame: np.ndarray, moving_mask: np.ndarray):
        colored_mask = cv2.applyColorMap(moving_mask, cv2.COLORMAP_JET)

        result = cv2.addWeighted(frame, 0.7, colored_mask, 0.3, 0)

        cv2.imshow('Original Frame', frame)
        cv2.imshow('Moving Objects Mask', moving_mask)
        cv2.imshow('Result', result)

        if self.background_model is not None:
            stat_map_normalized = cv2.normalize(self.background_model.statistical_map,
                                                None, 0, 255, cv2.NORM_MINMAX)
            cv2.imshow('Statistical Map', stat_map_normalized.astype(np.uint8))

            valid_regions_vis = (self.background_model.valid_regions * 255).astype(np.uint8)
            cv2.imshow('Valid Regions', valid_regions_vis)

    def cleanup(self):
        cv2.destroyAllWindows()
        if self.frame_provider:
            self.frame_provider.release()