import cv2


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
