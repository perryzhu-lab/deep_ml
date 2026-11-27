import numpy as np


def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    numerator = np.dot(xs, ys)
    denominator = np.dot(xs, xs) + caution
    return numerator / denominator
