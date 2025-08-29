import cv2
import numpy as np
from frame_providers import FrameProvider
from scripts.filters.lbsp import lbsp
from statistics import Statistics
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.get_hamming_distance import get_hamming_distance
from utils.pause import handle_pause


def run_lbsp_interframe_difference(frame_provider: FrameProvider):
    original_window = setup_window('original')
    previous_window = setup_window('previous frame')
    lbsp_window = setup_window('lbsp')
    updater_window = setup_window('updater')
    gt_window = setup_window('ground truth')

    statistics = Statistics()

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

        if lbsps.shape[0] == 0:
            lbsps = np.zeros_like(current_frame, dtype=np.int32)

        if previous_frame is None:
            continue

        result: np.ndarray = np.zeros_like(current_frame, dtype=np.uint8)

        for i in range(current_frame.shape[0]):
            for j in range(current_frame.shape[1]):

                if abs(int(previous_frame[i, j]) - int(current_frame[i, j])) <= tolerance:
                    descriptor_current, _, _, _ = lbsp(current_frame, i, j, t_d, t_rel)
                    descriptor_model, _, _, _ = lbsp(previous_frame, i, j, t_d, t_rel)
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

        gt_frame = frame_provider.get_ground_truth()
        if gt_frame is not None:
            cv2.imshow(gt_window, gt_frame)
            statistics.add_frame(gt_frame, result)

        counter += 1
        cv2.imshow(original_window, current_frame)
        cv2.imshow(previous_window, previous_frame)
        cv2.imshow(lbsp_window, result)
        cv2.imshow(updater_window, updater)
        cv2.imshow(gt_window, gt_frame)

        align_windows([original_window, previous_window, lbsp_window, updater_window, gt_window])

        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
    print(f'Statistics:\n{statistics}')
