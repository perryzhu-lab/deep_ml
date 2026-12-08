import numpy as np


# 第 15 步：计算平均绝对误差
def mean_absolute_error(y_true, y_pred):
    error = np.mean(np.abs(y_pred - y_true))
    value = float(error)
    return value


# 第 16 步：计算均方根误差
def root_mean_squared_error(y_true, y_pred):
    error = np.sqrt(np.mean((y_true - y_pred) ** 2))
    value = float(error)
    return value


# 第 17 步：计算决定系数 R²
def r_squared(y_true, y_pred):
    SS_res = float(np.sum((y_true - y_pred) ** 2))
    y_true_mean = float(np.mean(y_true))
    SS_tot = float(np.sum((y_true - y_true_mean) ** 2))
    if SS_tot == 0:
        r_2 = 0.0
    else:
        r_2 = 1 - SS_res / SS_tot
    return r_2


# 第 18 步：残差统计摘要
def residual_summary(y_true, y_pred):
    dict = {}
    error = y_true - y_pred
    mean = float(np.mean(error))
    dict["mean"] = mean
    std = float(np.std(error))
    dict["std"] = std
    median_abs = float(np.median(np.abs(error)))
    dict["median_abs"] = median_abs
    return dict


# 第 23 步：评估模型预测结果
def evaluate_predictions(y_true, y_pred):
    res = {}
    res["mae"] = mean_absolute_error(y_true, y_pred)
    res["rmse"] = root_mean_squared_error(y_true, y_pred)
    res["r2"] = r_squared(y_true, y_pred)
    res["residual_summary"] = residual_summary(y_true, y_pred)
    return res
