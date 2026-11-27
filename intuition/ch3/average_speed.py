import numpy as np


def average_speed(speeds):
    speeds = np.asarray(speeds, dtype=float)
    time = 1 / speeds
    return len(speeds) / np.sum(time)
