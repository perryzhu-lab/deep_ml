import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score
from sklearn.linear_model import LinearRegression


def cv_mse(estimator, X, y, k=5, random_state=0):
    # 1. 创建 KFold 划分器
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    # 2. 获取交叉验证评分
    scores = cross_val_score(
        estimator=estimator, X=X, y=y, cv=kf, scoring="neg_mean_squared_error"
    )
    # 3. 将负 MSE 转换为正 MSE
    mse = -scores
    # 4. 计算平均 MSE
    mean = np.mean(mse)
    # 5. 计算标准误 SE
    s = np.std(mse, ddof=1)
    se = s / np.sqrt(k)
    # 6. 保留两位小数，返回元组
    return (round(mean, 2), round(se, 2))


def loocv_mse(estimator, X, y):
    loo = LeaveOneOut()
    scores = cross_val_score(
        estimator=estimator, X=X, y=y, cv=loo, scoring="neg_mean_squared_error"
    )
    mse = -scores
    mean = np.mean(mse)
    return round(mean, 2)


def cv_spread_by_k(estimator, X, y, ks, seeds):
    ans = {}

    for k in ks:
        mse_list = []
        for seed in seeds:
            mse = cv_mse(estimator=estimator, X=X, y=y, k=k, random_state=seed)[0]
            mse_list.append(mse)
        mean = np.mean(mse_list)
        std = np.std(mse_list, ddof=1)
        ans[k] = (round(mean, 1), round(std, 1))

    return ans


def compare_with_loocv(estimator, X, y, ks, seeds):
    loocv = loocv_mse(estimator=estimator, X=X, y=y)
    kfold = cv_spread_by_k(estimator=estimator, X=X, y=y, ks=ks, seeds=seeds)
    return {"loocv": loocv, "kfold": kfold}


def bootstrap_coefficients(X, y, n_boot=200, random_state=0):
    n_samples, n_features = X.shape

    rng = np.random.default_rng(random_state)
    w = np.zeros((n_boot, n_features))

    for i in range(n_boot):
        indices = rng.integers(0, n_samples, n_samples)
        X_sample = X.iloc[indices]
        y_sample = y.iloc[indices]
        model = LinearRegression()
        model.fit(X_sample, y_sample)
        w[i] = model.coef_

    return w


def bootstrap_se(coefs):
    std = np.std(coefs, axis=0, ddof=1)
    return np.round(std, 2)


def ols_standard_errors(X, y):
    n, p = X.shape

    model = LinearRegression()
    model.fit(X=X, y=y)
    y_pred = model.predict(X=X)

    rss = np.sum((y - y_pred) ** 2)
    sigma_2 = rss / (n - p - 1)

    A = np.column_stack((np.ones(n), X))
    se = np.sqrt(sigma_2 * np.diag(np.linalg.inv(A.T @ A)))

    return np.round(se[1:], 2)
