import cv2

from frame_providers import FrameProvider
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.pause import handle_pause


def play_video_show_ground_truth(frame_provider: FrameProvider):
    original_window = setup_window('original')
    gt_window = setup_window('ground_truth')

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, gt_window]):
            break

        frame = frame_provider.read_next()
        frame_info = frame_provider.get_frame_info()

        if frame is None:
            break

        cv2.imshow(original_window, frame)

        align_windows([original_window, gt_window])

        gt_frame = frame_provider.get_ground_truth()
        if gt_frame is not None:
            cv2.imshow(gt_window, gt_frame)

        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
