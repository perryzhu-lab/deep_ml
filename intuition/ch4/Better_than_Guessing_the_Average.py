import numpy as np


def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect,
    # 0 for no better than guessing the average
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mse_model = np.mean((actual - predicted) ** 2)

    mean = np.mean(actual)
    mse_baseline = np.mean((actual - mean) ** 2)

    if mse_baseline == 0:
        if mse_model == 0:
            return 1
        else:
            return 0
        
    r_2 = 1 - mse_model / mse_baseline
    
    return r_2
