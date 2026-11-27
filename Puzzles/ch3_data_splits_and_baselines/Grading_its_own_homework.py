import numpy as np


def honest_score(predictions, answers, trained_on):
    valid_predictions = predictions[trained_on == 0]
    valid_answers = answers[trained_on == 0]

    acc = np.mean(valid_predictions == valid_answers)

    return acc
