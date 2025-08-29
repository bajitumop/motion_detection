import cv2
import numpy as np
from numba import njit

from frame_providers import FrameProvider
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.pause import handle_pause


def process_image(frame, threshold):
    result = frame.copy()

    # Обрабатываем первую строку (только горизонталь)
    for x in range(1, result.shape[1]):
        left_pixel = result[0, x - 1]
        current_pixel = result[0, x]
        if np.abs(int(current_pixel) - int(left_pixel)) <= threshold:
            result[0, x] = left_pixel

    # Обрабатываем первый столбец (только вертикаль)
    for y in range(1, result.shape[0]):
        top_pixel = result[y - 1, 0]
        current_pixel = result[y, 0]
        if np.abs(int(current_pixel) - int(top_pixel)) <= threshold:
            result[y, 0] = top_pixel

    # Обрабатываем оставшийся блок (1,1)-(n,m)
    for y in range(1, result.shape[0]):
        for x in range(1, result.shape[1]):
            left_pixel = result[y, x - 1]
            top_pixel = result[y - 1, x]
            current_pixel = result[y, x]

            # Проверяем разницу с левым и верхним пикселями
            diff_left = np.abs(int(current_pixel) - int(left_pixel))
            diff_top = np.abs(int(current_pixel) - int(top_pixel))

            # Если разница с обоими меньше или равна порогу, заменяем на их среднее
            if diff_left <= threshold and diff_top <= threshold:
                # result[y, x] = (left_pixel + top_pixel) // 2
                result[y, x] = left_pixel
            # Если разница с любым из них больше порога, оставляем текущий пиксель
            elif diff_left > threshold or diff_top > threshold:
                pass  # Текущий пиксель остается без изменений

    return result


def run_custom_filter_left_to_right(frame_provider: FrameProvider):
    original_window = setup_window('original')
    filter_window = setup_window('custom')

    threshold = 15

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, filter_window]):
            break

        frame = frame_provider.read_next()
        frame_info = frame_provider.get_frame_info()

        if frame is None:
            break

        filtered_frame = process_image(frame, threshold)

        cv2.imshow(original_window, frame)
        cv2.imshow(filter_window, filtered_frame)

        align_windows([original_window, filter_window])

        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
