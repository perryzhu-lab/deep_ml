import numpy as np


# 第 13 步：普通最小二乘法拟合
def ols_fit(X, y):
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    return theta


# 第 14 步：普通最小二乘法预测
def ols_predict(X, theta):
    y_pred = X @ theta
    return y_pred
