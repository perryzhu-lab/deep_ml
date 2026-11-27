import numpy as np


def final_grade(scores, weights):
    scores_sum = np.dot(scores, weights)
    weights_sum = np.sum(weights)
    return scores_sum / weights_sum
