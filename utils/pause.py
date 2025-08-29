import cv2


def handle_pause():
    key = cv2.waitKey(1) & 0xFF
    if key == ord('p'):
        cv2.waitKey(0) & 0xFF
