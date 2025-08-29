import numpy as np
from numba import njit


@njit()
def lbsp(frame: np.ndarray, i: int, j: int, t_d: float, t_rel: float):
    descriptor_abs = 0
    ones_count_abs = 0
    descriptor_rel = 0
    ones_count_rel = 0
    p = 0
    radius = 2
    height = frame.shape[0]
    width = frame.shape[1]

    for ii in range(i - radius, i + radius):
        for jj in range(j - radius, j + radius):
            if 0 <= ii < height and 0 <= jj < width:
                diff = abs(int(frame[ii, jj]) - int(frame[i, j]))
                if diff < t_d:
                    ones_count_abs += 1
                    descriptor_abs += 2 ** p

                if diff < frame[i, j] * t_rel:
                    ones_count_rel += 1
                    descriptor_rel += 2 ** p

            p += 1

    return descriptor_abs, ones_count_abs, descriptor_rel, ones_count_rel
