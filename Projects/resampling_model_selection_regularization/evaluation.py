import numpy as np
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from Projects.resampling_model_selection_regularization.dimension_reduction import (
    best_components,
    pcr_curve,
    pcr_model,
    pls_curve,
    pls_model,
)
from Projects.resampling_model_selection_regularization.regularization import (
    choose_penalty,
    ridge_model,
)
from Projects.resampling_model_selection_regularization.subset_selection import (
    choose_subset,
)


def fit_all(X, y, cv, alphas):
    models = {}
    features = X.columns.tolist()

    # OLS
    ols = LinearRegression()
    ols.fit(X[features], y)
    models["ols"] = (ols, features, None)

    # Forward
    size_min, size_1se, features_1se = choose_subset(X, y, direction="forward", cv=cv)
    forward = LinearRegression()
    forward.fit(X[features_1se], y)
    models["forward_1se"] = (forward, features_1se, size_1se)

    # ridge
    value_min, value_1se = choose_penalty(ridge_model, X, y, alphas, cv)
    ridge = ridge_model(alpha=value_1se)
    ridge.fit(X[features], y)
    models["ridge_1se"] = (ridge, features, value_1se)

    # LassoCV
    lassocv = make_pipeline(
        StandardScaler(), LassoCV(cv=cv, max_iter=20000, random_state=0)
    )
    lassocv.fit(X[features], y)
    alpha = np.round(lassocv.named_steps["lassocv"].alpha_, 4)
    models["lasso_cv"] = (lassocv, features, alpha)

    # PCR
    components, means, ses = pcr_curve(X, y, cv)
    m_min, m_1se = best_components(components, means, ses)
    pcr = pcr_model(n_components=m_1se)
    pcr.fit(X[features], y)
    models["pcr_1se"] = (pcr, features, m_1se)

    # PLS
    components, means, ses = pls_curve(X, y, cv)
    m_min, m_1se = best_components(components, means, ses)
    pls = pls_model(n_components=m_1se)
    pls.fit(X[features], y)
    models["pls_1se"] = (pls, features, m_1se)

    return models


def test_report(models, X_test, y_test):
    report = {}

    for name, (model, features, setting) in models.items():
        # 1. 使用对应的特征进行预测，并展平结果
        y_pred = model.predict(X_test[features]).flatten()
        # 2. 计算 RMSE，保留一位小数
        rmse = np.round(np.sqrt(mean_squared_error(y_pred=y_pred, y_true=y_test)), 1)
        # 3. 判断是否为 lasso_cv，分别统计特征数量
        if name == "lasso_cv":
            coef = model.named_steps["lassocv"].coef_
            n_features = np.count_nonzero(coef)
        else:
            n_features = len(features)
        # 4. 保存到 report 字典
        report[name] = {
            "rmse": rmse,
            "n_features": n_features,
            "setting": setting,
        }
    return report


def best_method(report):
    return min(report, key=lambda x: report[x]["rmse"])


def format_table(report):
    # 排序
    names = sorted(report, key=lambda x: report[x]["rmse"])
    # 转化
    lines = []
    for name in names:
        rmse = report[name]["rmse"]
        n_features = report[name]["n_features"]
        setting = report[name]["setting"]
        str = f"{name:12s} rmse={rmse:6.1f} features={n_features:2d} setting={setting}"
        lines.append(str)
    return lines
