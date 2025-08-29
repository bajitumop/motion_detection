import cv2

from frame_providers import FrameProvider
from statistics import Statistics
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.pause import handle_pause


def run_opencv_background_subtractor(frame_provider: FrameProvider):
    original_window = setup_window('video')
    mask_window = setup_window('mask')
    gt_window = setup_window('ground truth')

    statistics = Statistics()
    background_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, mask_window]):
            break

        frame = frame_provider.read_next()
        if frame is None:
            break

        fg_mask = background_subtractor.apply(frame)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        _, result = cv2.threshold(fg_mask, 50, 255, cv2.THRESH_BINARY)

        gt_frame = frame_provider.get_ground_truth()
        if gt_frame is not None:
            cv2.imshow(gt_window, gt_frame)
            statistics.add_frame(gt_frame, result)

        cv2.imshow(original_window, frame)
        cv2.imshow(mask_window, result)
        cv2.imshow(gt_window, gt_frame)

        align_windows([original_window, mask_window, gt_window])

        frame_info = frame_provider.get_frame_info()
        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
    print(f'Statistics:\n{statistics}')
