import os
import time

import cv2

from frame_providers.frame_provider import FrameProvider


class SequencedFrameFileProvider(FrameProvider):
    def __init__(self, directory_name: str, ground_truth_directory: str, skip: int = 0, grayscale: bool = True):
        self._files = sorted([os.path.join(directory_name, f) for f in os.listdir(directory_name)])

        self._ground_truth_files = sorted(
            [os.path.join(ground_truth_directory, f) for f in os.listdir(ground_truth_directory)])
        self._current_position = skip
        self.start_time = time.time()
        self._skip = skip
        self.grayscale = grayscale

    def can_read(self) -> bool:
        return 0 <= self._current_position < len(self._files)

    def read_next(self) -> cv2.Mat:
        if not self.can_read():
            raise Exception("Can't read next frame")

        file = self._files[self._current_position]
        self._current_position += 1
        return self._read(file)

    def get_frame_info(self) -> str:
        total = len(self._files)
        digits = len(str(abs(total)))
        padded_pos = str(self._current_position).rjust(digits, '0')
        percent = self._current_position / total * 100
        file_name = os.path.basename(self._files[self._current_position - 1])
        fps = (self._current_position - self._skip) / (time.time() - self.start_time)
        return f'{padded_pos} / {total} = {percent:.0f}% ({file_name}). FPS: {fps:.1f}'

    def get_ground_truth(self) -> cv2.Mat:
        if self._current_position == 0:
            raise Exception("No frame has been read yet")

        gt_file = self._ground_truth_files[self._current_position - 1]
        return self._read(gt_file)

    def release(self) -> None:
        pass

    def _read(self, file: str) -> cv2.Mat:
        color_flag = cv2.IMREAD_COLOR
        if self.grayscale:
            color_flag = cv2.IMREAD_GRAYSCALE

        return cv2.imread(file, color_flag)
