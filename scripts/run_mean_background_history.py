import cv2
import numpy as np

from frame_providers import FrameProvider
from statistics import Statistics
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.buffered_linked_list import BufferedLinkedList
from utils.pause import handle_pause


def run_mean_background_history(frame_provider: FrameProvider):
    original_window = setup_window('original')
    background_model_window = setup_window('background model')
    result_window = setup_window('result')
    gt_window = setup_window('ground truth')

    statistics = Statistics()

    tolerance = 30

    background_history_size = 10
    background_history = None
    counter = 0

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, background_model_window, result_window, gt_window]):
            break

        current_frame = frame_provider.read_next()

        if current_frame is None:
            break

        if background_history is None:
            background_history = [[BufferedLinkedList(background_history_size) for _ in range(current_frame.shape[1])]
                                  for _ in range(current_frame.shape[0])]

        background_model: np.ndarray = np.zeros_like(current_frame, dtype=np.uint8)
        for i in range(current_frame.shape[0]):
            for j in range(current_frame.shape[1]):
                if counter < background_history_size:
                    background_history[i][j].add(current_frame[i, j])
                else:
                    background_model[i, j] = background_history[i][j].mean()

        if counter < background_history_size:
            counter += 1
            continue

        result: np.ndarray = np.zeros_like(current_frame, dtype=np.uint8)

        for i in range(current_frame.shape[0]):
            for j in range(current_frame.shape[1]):
                current_pixel = current_frame[i, j]
                background_pixel = background_model[i, j]
                if abs(int(current_pixel) - int(background_pixel)) >= tolerance:
                    result[i, j] = 255
                else:
                    result[i, j] = 0

        if counter >= background_history_size:
            for i in range(result.shape[0]):
                for j in range(result.shape[1]):
                    if result[i, j] == 0:
                        background_history[i][j].add(current_frame[i, j])

        gt_frame = frame_provider.get_ground_truth()
        if gt_frame is not None:
            cv2.imshow(gt_window, gt_frame)
            statistics.add_frame(gt_frame, result)

        counter += 1
        cv2.imshow(original_window, current_frame)
        cv2.imshow(background_model_window, background_model)
        cv2.imshow(result_window, result)
        cv2.imshow(gt_window, gt_frame)

        align_windows([original_window, background_model_window, result_window, gt_window])

        frame_info = frame_provider.get_frame_info()
        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
    print(f'Statistics:\n{statistics}')
