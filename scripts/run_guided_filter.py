import cv2

from frame_providers import FrameProvider
from utils.window_utils import align_windows, any_window_closed, setup_window
from utils.pause import handle_pause


def run_guided_filter(frame_provider: FrameProvider):
    original_window = setup_window('original')
    filter_window = setup_window('guided')

    radius = 5
    eps = 0.01
    prev_frame = None
    counter = 0

    while frame_provider.can_read():
        handle_pause()
        if any_window_closed([original_window, filter_window]):
            break

        frame = frame_provider.read_next()
        frame_info = frame_provider.get_frame_info()

        if frame is None:
            break

        if prev_frame is None:
            prev_frame = frame
            continue

        filtered_frame = cv2.ximgproc.guidedFilter(prev_frame, frame, radius, eps)

        if counter % 5 == 0:
            prev_frame = frame

        cv2.imshow(original_window, frame)
        cv2.imshow(filter_window, filtered_frame)

        align_windows([original_window, filter_window])

        cv2.setWindowTitle(original_window, frame_info)

        counter += 1

    frame_provider.release()
