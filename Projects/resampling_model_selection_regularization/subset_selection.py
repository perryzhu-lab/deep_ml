import numpy as np
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score


def select_features(X, y, k, direction, cv):
    # 1. 创建 SequentialFeatureSelector
    sfs = SequentialFeatureSelector(
        estimator=LinearRegression(),
        n_features_to_select=k,
        direction=direction,
        cv=cv,
        scoring="neg_mean_squared_error",
    )
    # 2. 调用 fit() 执行特征选择
    sfs.fit(X, y)
    # 3. 使用 get_support() 获取布尔掩码
    mask = sfs.get_support()
    # 4. 获取选中的特征名称
    features = X.columns[mask]
    # 5. 返回特征名称列表
    return list(features)


def stepwise_path(X, y, direction, cv):
    n_features = X.shape[1]
    features_dict = {}
    for i in range(1, n_features):
        features_dict[i] = select_features(X, y, i, direction, cv)
    features_dict[n_features] = list(X.columns)
    return features_dict


def score_path(X, y, path, cv):
    sizes = sorted(path)
    means = []
    ses = []
    for k in sizes:
        X_sub = X[path[k]]
        scores = cross_val_score(
            estimator=LinearRegression(),
            X=X_sub,
            y=y,
            cv=cv,
            scoring="neg_mean_squared_error",
        )
        mse = -scores
        mean = np.mean(mse)
        s = np.std(mse, ddof=1)
        se = s / np.sqrt(len(scores))
        means.append(round(mean, 1))
        ses.append(round(se, 1))

    return (sizes, means, ses)


def best_size(sizes, means):
    indice = np.argmin(means)
    return sizes[indice]


def one_se_rule(values, means, ses, prefer="smaller"):
    means = np.asarray(means)
    values = np.asarray(values)
    i_min = np.argmin(means)
    threshold = means[i_min] + ses[i_min]
    mask = means <= threshold
    candidates = values[mask]
    if prefer == "smaller":
        return np.min(candidates)
    else:
        return np.max(candidates)


def choose_subset(X, y, direction, cv):
    path = stepwise_path(X, y, direction, cv)
    sizes, means, ses = score_path(X, y, path, cv)
    size_min = best_size(sizes, means)
    size_1se = one_se_rule(sizes, means, ses, prefer="smaller")
    features_1se = path[size_1se]
    return (size_min, size_1se, features_1se)
