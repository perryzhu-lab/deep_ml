import numpy as np


def average_growth(factors):
    beishu = np.prod(factors)
    return beishu ** (1 / len(factors))
