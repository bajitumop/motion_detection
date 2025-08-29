import cv2
import numpy as np
import random
from abc import ABC, abstractmethod
from numba import njit


class BufferedLinkedList:
    def __init__(self, max_size):
        self._buffer: np.ndarray = np.zeros(max_size, dtype=np.uint8)
        self._head = 0
        self._tail = 0
        self._count = 0

    def __iter__(self):
        for i in range(self._count):
            index = (self._head + i) % len(self._buffer)
            yield self._buffer[index]

    def add(self, item):
        self._buffer[self._tail] = item
        self._tail = (self._tail + 1) % len(self._buffer)

        if self._count < len(self._buffer):
            self._count += 1
        else:
            self._head = (self._head + 1) % len(self._buffer)

    def mean(self) -> np.uint8:
        return np.mean(self._buffer)


class FrameProvider(ABC):
    """Абстрактный базовый класс для получения кадров видео"""

    @abstractmethod
    def can_read(self) -> bool:
        """Проверяет, доступны ли кадры для чтения"""
        pass

    @abstractmethod
    def read_next(self) -> cv2.Mat:
        """Возвращает следующий кадр видео"""
        pass

    @abstractmethod
    def get_frame_info(self) -> str:
        """Возвращает метаинформацию о текущем кадре"""
        pass

    @abstractmethod
    def get_ground_truth(self) -> cv2.Mat:
        """Возвращает ground truth маску для текущего кадра (опционально)"""
        pass

    @abstractmethod
    def release(self) -> None:
        """Освобождает ресурсы"""
        pass


def lbsp_kuwahara_algorithm(frame_provider: FrameProvider):
    original_window = setup_window('original')
    kuwahara_window = setup_window('kuwahara')
    background_model_window = setup_window('background model')
    lbsp_window = setup_window('lbsp')
    updater_window = setup_window('updater')

    current_frame = None
    lbsps: np.ndarray = np.array([])
    tolerance = 30

    structuring_element: np.ndarray = np.ones((3, 3), np.uint8)
    structuring_element[0, 0] = 0
    structuring_element[0, 2] = 0
    structuring_element[2, 0] = 0
    structuring_element[2, 2] = 0

    t_desc = 18
    k = 0.5
    t_d = 30
    t_rel = 0.365
    background_history_size = 10
    chance_to_update = 16
    matched_pixels_to_count = 3
    background_history = None
    counter = 0

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, lbsp_window]):
            break

        previous_frame = current_frame
        current_frame = frame_provider.read_next()
        frame_info = frame_provider.get_frame_info()

        if current_frame is None:
            break

        if background_history is None:
            background_history = [[BufferedLinkedList(background_history_size) for _ in range(current_frame.shape[1])]
                                  for _ in range(current_frame.shape[0])]

        if lbsps.shape[0] == 0:
            lbsps = np.zeros_like(current_frame, dtype=np.int32)

        if previous_frame is None:
            continue

        filtered_frame = kuwahara_filter(current_frame, 3)

        background_model: np.ndarray = np.zeros_like(filtered_frame, dtype=np.uint8)
        for i in range(filtered_frame.shape[0]):
            for j in range(filtered_frame.shape[1]):
                background_model[i, j] = background_history[i][j].mean()

        result: np.ndarray = np.zeros_like(filtered_frame, dtype=np.uint8)

        for i in range(filtered_frame.shape[0]):
            for j in range(filtered_frame.shape[1]):
                current_pixel = filtered_frame[i, j]
                matched = sum(1 for background_pixel in background_history[i][j]
                              if abs(int(background_pixel) - int(current_pixel)) <= tolerance)
                if counter < background_history_size:
                    background_history[i][j].add(current_pixel)

                if matched >= matched_pixels_to_count:
                    descriptor_current, _, _, _ = lbsp(filtered_frame, i, j, t_d, t_rel)
                    descriptor_model, _, _, _ = lbsp(background_model, i, j, t_d, t_rel)
                    difference = get_hamming_distance(descriptor_current, descriptor_model)
                    if difference > t_desc * k:
                        result[i, j] = 255
                    else:
                        result[i, j] = 0
                else:
                    result[i, j] = 255

        eroded_image = cv2.GaussianBlur(result, (3, 3), 1)
        _, eroded_image = cv2.threshold(eroded_image, 200, 255, cv2.THRESH_BINARY)

        updater = eroded_image

        if counter >= background_history_size and random.randint(0, chance_to_update - 1) == 0:
            for i in range(updater.shape[0]):
                for j in range(updater.shape[1]):
                    if updater[i, j] == 0:
                        background_history[i][j].add(filtered_frame[i, j])

        counter += 1
        cv2.imshow(original_window, current_frame)
        cv2.imshow(kuwahara_window, filtered_frame)
        cv2.imshow(background_model_window, background_model)
        cv2.imshow(lbsp_window, result)
        cv2.imshow(updater_window, updater)

        align_windows([original_window, kuwahara_window, background_model_window, lbsp_window, updater_window])

        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()


@njit(parallel=True)
def kuwahara_filter(image: cv2.Mat, window_size: int) -> np.ndarray:
    height, width = image.shape
    half_window = window_size // 2
    result: np.ndarray = np.zeros_like(image, dtype=np.uint8)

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


@njit()
def lbsp(frame: np.ndarray, i: int, j: int, t_d: float, t_rel: float):
    descriptor_abs = 0
    ones_count_abs = 0
    descriptor_rel = 0
    ones_count_rel = 0
    p = 0
    radius = 2
    height = frame.shape[0]
    width = frame.shape[1]

    for ii in range(i - radius, i + radius):
        for jj in range(j - radius, j + radius):
            if 0 <= ii < height and 0 <= jj < width:
                diff = abs(int(frame[ii, jj]) - int(frame[i, j]))
                if diff < t_d:
                    ones_count_abs += 1
                    descriptor_abs += 2 ** p

                if diff < frame[i, j] * t_rel:
                    ones_count_rel += 1
                    descriptor_rel += 2 ** p

            p += 1

    return descriptor_abs, ones_count_abs, descriptor_rel, ones_count_rel


def get_hamming_distance(number1, number2):
    xor_result = number1 ^ number2
    hamming_distance = 0

    while xor_result:
        hamming_distance += 1
        xor_result = xor_result & (xor_result - 1)

    return hamming_distance


def handle_pause():
    key = cv2.waitKey(1) & 0xFF
    if key == ord('p'):
        cv2.waitKey(0) & 0xFF


def align_windows(windows, start_x=1400, start_y=100, windows_per_row=2) -> None:
    _, _, window_width, window_height = cv2.getWindowImageRect(windows[0])
    window_height += 30

    current_x = start_x
    current_y = start_y

    for i, window in enumerate(windows):

        cv2.moveWindow(window, current_x, current_y)

        current_x += window_width

        if (i + 1) % windows_per_row == 0:
            current_x = start_x
            current_y += window_height


def any_window_closed(windows: list[str]) -> bool:
    for window in windows:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return True
    return False


def setup_window(name: str) -> str:
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(name, 1000, 100)
    return name
