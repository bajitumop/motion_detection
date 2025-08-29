from abc import ABC, abstractmethod

import cv2


class FrameProvider(ABC):

    @abstractmethod
    def can_read(self) -> bool:
        pass

    @abstractmethod
    def read_next(self) -> cv2.Mat:
        pass

    @abstractmethod
    def get_frame_info(self) -> str:
        pass

    @abstractmethod
    def get_ground_truth(self) -> cv2.Mat:
        pass

    @abstractmethod
    def release(self) -> None:
        pass
