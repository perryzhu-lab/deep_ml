import numpy as np


def bias_variance_decomp(predictions, y_true):
    predictions = np.asarray(predictions)
    y_true = np.asarray(y_true)
    B, M = predictions.shape
    bias_2 = 0
    var = 0
    mse = 0
    for j in range(M):
        y_j_mean = np.mean(predictions[:, j])
        bias_j_2 = (y_j_mean - y_true[j]) ** 2
        bias_2 += bias_j_2
        var_j = np.var(predictions[:, j])
        var += var_j
        mse_j = np.mean((predictions[:, j] - y_true[j]) ** 2)
        mse += mse_j
    return {
        "bias_squared": float(bias_2 / M),
        "variance": float(var / M),
        "mse": float(mse / M),
    }
