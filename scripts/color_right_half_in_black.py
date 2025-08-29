import time

import cv2

from frame_providers import FrameProvider
from utils.pause import handle_pause
from utils.window_utils import any_window_closed, setup_window


def color_right_half_in_black(frame_provider: FrameProvider):
    original_window = setup_window('original')

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window]):
            break

        frame = frame_provider.read_next()

        if frame is None:
            break

        height, width = frame.shape[:2]
        midpoint = width // 2
        frame[:, midpoint:] = 0

        # Output
        cv2.imshow(original_window, frame)

        frame_info = frame_provider.get_frame_info()
        cv2.setWindowTitle(original_window, frame_info)

    frame_provider.release()
