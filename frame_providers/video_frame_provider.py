import cv2
import os

from frame_providers.frame_provider import FrameProvider


class VideoFrameProvider(FrameProvider):
    def __init__(self, file_name, grayscale: bool = True):
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File {file_name} is not found")

        self._capture = cv2.VideoCapture(file_name)
        self.counter = 0
        self.grayscale = grayscale

    def can_read(self):
        return self._capture.grab()

    def read_next(self):
        ret, frame = self._capture.read()
        if not ret:
            return None

        if self.grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        self.counter += 1
        return frame

    def get_frame_info(self):
        return f"Frame #{self.counter}"

    def get_ground_truth(self):
        return None

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
