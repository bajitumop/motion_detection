import numpy as np


class BufferedLinkedList:
    def __init__(self, max_size):
        self._buffer: np.ndarray = np.zeros(max_size, dtype=np.uint8)
        self._head = 0
        self._tail = 0
        self._count = 0

    def __iter__(self):
        for i in range(self._count):
            index = (self._head + i) % len(self._buffer)
            yield self._buffer[index]

    def add(self, item):
        self._buffer[self._tail] = item
        self._tail = (self._tail + 1) % len(self._buffer)

        if self._count < len(self._buffer):
            self._count += 1
        else:
            self._head = (self._head + 1) % len(self._buffer)

    def mean(self) -> np.uint8:
        return np.mean(self._buffer)
