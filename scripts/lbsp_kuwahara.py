import cv2
import numpy as np
from collections import deque
import time

from frame_providers import FrameProvider


class LBPMotionDetector:
    def __init__(self, Tdesc=12, Tint=75, N=15, alpha=0.5, Trel=0.365):
        self.Tdesc = Tdesc
        self.Tint = Tint
        self.N = N
        self.alpha = alpha
        self.Trel = Trel

        self.background_lbp = None
        self.background_intensity = None
        self.frame_history = deque(maxlen=N)

        self.initialized = False

        self.neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                          (1, 1), (1, 0), (1, -1), (0, -1)]

    def kuwahara_filter(self, image, window_size=5):
        if len(image.shape) == 3:
            result = np.zeros_like(image)
            for c in range(image.shape[2]):
                result[:, :, c] = self._kuwahara_single_channel(image[:, :, c], window_size)
            return result
        else:
            return self._kuwahara_single_channel(image, window_size)

    def _kuwahara_single_channel(self, channel, window_size):
        h, w = channel.shape
        result = np.copy(channel)
        half_size = window_size // 2

        for y in range(half_size, h - half_size):
            for x in range(half_size, w - half_size):
                quadrants = [
                    channel[y - half_size:y, x - half_size:x],
                    channel[y - half_size:y, x:x + half_size],
                    channel[y:y + half_size, x - half_size:x],
                    channel[y:y + half_size, x:x + half_size]
                ]

                min_var = float('inf')
                best_mean = channel[y, x]

                for quad in quadrants:
                    if quad.size > 0:
                        var = np.var(quad)
                        if var < min_var:
                            min_var = var
                            best_mean = np.mean(quad)

                result[y, x] = best_mean

        return result

    def compute_lbp(self, image, x, y):
        if len(image.shape) == 3:
            lbp_values = np.zeros(image.shape[2], dtype=np.uint8)
            for c in range(image.shape[2]):
                lbp_values[c] = self._compute_lbp_single_channel(image[:, :, c], x, y)
            return lbp_values
        else:
            return self._compute_lbp_single_channel(image, x, y)

    def _compute_lbp_single_channel(self, channel, x, y):
        h, w = channel.shape
        center_value = channel[y, x]
        lbp_value = 0

        for i, (dx, dy) in enumerate(self.neighbors):
            nx, ny = x + dx, y + dy

            if 0 <= nx < w and 0 <= ny < h:
                neighbor_value = channel[ny, nx]

                threshold = self.Trel * center_value

                if abs(neighbor_value - center_value) < threshold:
                    lbp_value |= (1 << i)

        return lbp_value

    def hamming_distance(self, lbp1, lbp2):
        if isinstance(lbp1, np.ndarray) and isinstance(lbp2, np.ndarray):
            return np.sum([bin(a ^ b).count('1') for a, b in zip(lbp1, lbp2)])
        else:
            return bin(lbp1 ^ lbp2).count('1')

    def initialize_background(self, frames):
        print(f"Initializing background model on {len(frames)} frames...")

        if not frames:
            raise ValueError("No frames for initialization")

        first_frame = frames[0]
        h, w = first_frame.shape[:2]
        channels = first_frame.shape[2] if len(first_frame.shape) == 3 else 1

        if channels > 1:
            self.background_lbp = np.zeros((h, w, channels, self.N), dtype=np.uint8)
            self.background_intensity = np.zeros((h, w, channels, self.N), dtype=np.float32)
        else:
            self.background_lbp = np.zeros((h, w, self.N), dtype=np.uint8)
            self.background_intensity = np.zeros((h, w, self.N), dtype=np.float32)

        for frame_idx, frame in enumerate(frames):
            filtered_frame = self.kuwahara_filter(frame)

            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    lbp_desc = self.compute_lbp(filtered_frame, x, y)

                    if channels > 1:
                        for c in range(channels):
                            self.background_lbp[y, x, c, frame_idx] = lbp_desc[c]
                            self.background_intensity[y, x, c, frame_idx] = filtered_frame[y, x, c]
                    else:
                        self.background_lbp[y, x, frame_idx] = lbp_desc
                        self.background_intensity[y, x, frame_idx] = filtered_frame[y, x]

        self.initialized = True
        print("Background model initialized")

    def is_pixel_foreground(self, x, y, current_frame, current_lbp):
        channels = current_frame.shape[2] if len(current_frame.shape) == 3 else 1

        total_descriptor_distance = 0
        total_intensity_distance = 0

        for c in range(channels):
            if channels > 1:
                current_lbp_val = current_lbp[c]
                current_intensity = current_frame[y, x, c]
                bg_lbp = np.median(self.background_lbp[y, x, c, :])
                bg_intensity = np.median(self.background_intensity[y, x, c, :])
            else:
                current_lbp_val = current_lbp
                current_intensity = current_frame[y, x]
                bg_lbp = np.median(self.background_lbp[y, x, :])
                bg_intensity = np.median(self.background_intensity[y, x, :])

            descriptor_distance = bin(int(current_lbp_val) ^ int(bg_lbp)).count('1')

            if descriptor_distance >= self.Tdesc * current_intensity * self.alpha / 255.0:
                return True

            intensity_distance = abs(float(current_intensity) - float(bg_intensity))

            if intensity_distance > self.Tint * self.alpha:
                return True

            total_descriptor_distance += descriptor_distance
            total_intensity_distance += intensity_distance

        avg_intensity = np.mean(current_frame[y, x]) if channels > 1 else current_frame[y, x]
        return (total_descriptor_distance > self.Tdesc * avg_intensity / 255.0 or
                total_intensity_distance > self.Tint)

    def detect_motion(self, frame):
        if not self.initialized:
            raise RuntimeError("Background model not initialized")

        h, w = frame.shape[:2]

        filtered_frame = self.kuwahara_filter(frame)

        motion_mask = np.zeros((h, w), dtype=np.uint8)

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                current_lbp = self.compute_lbp(filtered_frame, x, y)

                if self.is_pixel_foreground(x, y, filtered_frame, current_lbp):
                    motion_mask[y, x] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)

        return motion_mask

    def update_background(self, frame, mask=None):
        if not self.initialized:
            return

        h, w = frame.shape[:2]
        channels = frame.shape[2] if len(frame.shape) == 3 else 1

        filtered_frame = self.kuwahara_filter(frame)

        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if mask is None or mask[y, x] == 0:
                    new_lbp = self.compute_lbp(filtered_frame, x, y)

                    if channels > 1:
                        for c in range(channels):
                            self.background_lbp[y, x, c, :-1] = self.background_lbp[y, x, c, 1:]
                            self.background_lbp[y, x, c, -1] = new_lbp[c]

                            self.background_intensity[y, x, c, :-1] = self.background_intensity[y, x, c, 1:]
                            self.background_intensity[y, x, c, -1] = filtered_frame[y, x, c]
                    else:
                        self.background_lbp[y, x, :-1] = self.background_lbp[y, x, 1:]
                        self.background_lbp[y, x, -1] = new_lbp

                        self.background_intensity[y, x, :-1] = self.background_intensity[y, x, 1:]
                        self.background_intensity[y, x, -1] = filtered_frame[y, x]


def process_video_with_lbp(frame_provider: FrameProvider, Tdesc=12, Tint=75, N=15, alpha=0.5, Trel=0.365, return_type='mask'):
    detector = LBPMotionDetector(Tdesc=Tdesc, Tint=Tint, N=N, alpha=alpha, Trel=Trel)

    print("Collecting frames for background model initialization...")

    init_frames = []
    frame_count = 0

    while frame_provider.can_read() and len(init_frames) < N:
        frame = frame_provider.read_next()
        if frame is not None:
            init_frames.append(frame.copy())
            frame_count += 1
            print(f"Collected frames for initialization: {len(init_frames)}/{N}")

    if len(init_frames) < N:
        print(f"Warning: collected only {len(init_frames)} frames out of {N} required")
        if len(init_frames) == 0:
            print("Error: failed to get frames for initialization")
            return

    detector.initialize_background(init_frames)

    print("Starting frame processing...")
    processed_frames = 0
    start_time = time.time()

    try:
        while frame_provider.can_read():
            frame = frame_provider.read_next()
            if frame is None:
                break

            motion_mask = detector.detect_motion(frame)

            if return_type == 'mask':
                result = motion_mask

            elif return_type == 'colored_mask':
                result = cv2.applyColorMap(motion_mask, cv2.COLORMAP_HOT)

            elif return_type == 'overlay':
                motion_colored = cv2.applyColorMap(motion_mask, cv2.COLORMAP_HOT)
                if len(frame.shape) == 3:
                    result = cv2.addWeighted(frame, 0.7, motion_colored, 0.3, 0)
                else:
                    frame_colored = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    result = cv2.addWeighted(frame_colored, 0.7, motion_colored, 0.3, 0)

            elif return_type == 'combined':
                motion_colored = cv2.applyColorMap(motion_mask, cv2.COLORMAP_HOT)
                if len(frame.shape) == 3:
                    overlay = cv2.addWeighted(frame, 0.7, motion_colored, 0.3, 0)
                    result = np.hstack([frame, overlay])
                else:
                    frame_colored = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    overlay = cv2.addWeighted(frame_colored, 0.7, motion_colored, 0.3, 0)
                    result = np.hstack([frame_colored, overlay])

            elif return_type == 'all':
                motion_colored = cv2.applyColorMap(motion_mask, cv2.COLORMAP_HOT)
                if len(frame.shape) == 3:
                    overlay = cv2.addWeighted(frame, 0.7, motion_colored, 0.3, 0)
                    combined = np.hstack([frame, overlay])
                else:
                    frame_colored = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    overlay = cv2.addWeighted(frame_colored, 0.7, motion_colored, 0.3, 0)
                    combined = np.hstack([frame_colored, overlay])

                result = {
                    'original': frame,
                    'mask': motion_mask,
                    'colored_mask': motion_colored,
                    'overlay': overlay,
                    'combined': combined
                }

            else:
                raise ValueError(f"Unsupported return type: {return_type}")

            processed_frames += 1

            detector.update_background(frame, motion_mask)

            if processed_frames % 30 == 0:
                elapsed = time.time() - start_time
                fps = processed_frames / elapsed if elapsed > 0 else 0
                print(f"Processed frames: {processed_frames}, FPS: {fps:.2f}")

            yield result

    except Exception as e:
        print(f"Processing error: {e}")

    finally:
        frame_provider.release()

        elapsed = time.time() - start_time
        if processed_frames > 0:
            avg_fps = processed_frames / elapsed if elapsed > 0 else 0
            print(f"\nProcessing completed:")
            print(f"Total frames: {processed_frames}")
            print(f"Processing time: {elapsed:.2f} sec")
            print(f"Average FPS: {avg_fps:.2f}")