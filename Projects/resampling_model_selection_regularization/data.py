import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def load_data():
    data = load_diabetes(as_frame=True)
    X = data.data
    y = data.target
    return (X, y)


def describe_data(X, y):
    n, p = X.shape
    features = list(X.columns)
    y_mean = round(y.mean(), 2)
    return {"n": n, "p": p, "features": features, "y_mean": y_mean}


def train_test(X, y, test_size=0.25, random_state=0):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return (X_train, X_test, y_train, y_test)


def poly_model(degree):
    model = make_pipeline(PolynomialFeatures(degree=degree), LinearRegression())
    return model


def validation_set_curve(X, y, feature, degrees, random_state):
    # 划分数据
    X_train, X_val, y_train, y_val = train_test(
        X=X[[feature]], y=y, test_size=0.5, random_state=random_state
    )

    results = {}

    for degree in degrees:
        # 1. 创建模型
        model = poly_model(degree)
        # 2. 训练模型
        model.fit(X_train, y_train)
        # 3. 预测验证集
        y_pred = model.predict(X_val)
        # 4. 计算 MSE
        mse = mean_squared_error(y_pred=y_pred, y_true=y_val)
        # 5. 保留一位小数，存入字典
        results[degree] = round(mse, 1)

    return results


def curve_spread(X, y, feature, degrees, seeds):
    mse_dict = {}
    ans = {}
    for degree in degrees:
        mse_dict[degree] = []
    for seed in seeds:
        results = validation_set_curve(X, y, feature, degrees, seed)
        
        for degree in degrees:
            mse_dict[degree].append(results[degree])
    for degree in degrees:
        spread = max(mse_dict[degree]) - min(mse_dict[degree])
        ans[degree] = round(spread, 1)
    return ans
