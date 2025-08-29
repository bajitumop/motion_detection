import cv2

from frame_providers import FrameProvider
from utils.pause import handle_pause
from utils.window_utils import any_window_closed, setup_window


def play_video(frame_provider: FrameProvider):
    window_name = setup_window('video')

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([window_name]):
            break

        frame = frame_provider.read_next()
        frame_info = frame_provider.get_frame_info()

        if frame is None:
            break

        cv2.imshow(window_name, frame)
        cv2.setWindowTitle(window_name, frame_info)

    frame_provider.release()
