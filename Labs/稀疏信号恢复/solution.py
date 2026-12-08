import numpy as np
from sklearn.linear_model import Lasso


def sparse_group_lasso(X, y, groups, max_iter=1000, tol=1e-6):
    N, D = X.shape
    w = np.zeros(D)

    group_indices = []

    for g in np.unique(groups):
        indices = np.flatnonzero(groups == g)
        group_indices.append(indices)

    corr = X.T @ y / N
    alpha1 = 0.01 * np.max(np.abs(corr))
    group_norms = []
    for idx in group_indices:
        norm = np.linalg.norm(corr[idx])
        group_norms.append(norm)
    alpha2 = 0.05 * np.max(group_norms)

    L = max(np.linalg.norm(X, ord=2) ** 2 / N, 1e-12)
    learning_rate = 1 / L

    for _ in range(max_iter):
        w_old = w.copy()
        grad = (X.T @ (X @ w - y)) / N
        w = w_old - learning_rate * grad

        tau1 = learning_rate * alpha1
        w = np.sign(w) * np.maximum(np.abs(w) - tau1, 0)

        tau2 = learning_rate * alpha2

        for idx in group_indices:
            norm = np.linalg.norm(w[idx], ord=2)

            if norm <= tau2:
                w[idx] = 0
            else:
                w[idx] = (1 - tau2 / norm) * w[idx]

        if np.linalg.norm(w - w_old, ord=2) < tol:
            break

    return w


def recover(X, y, groups):
    scales = np.linalg.norm(X, axis=0)
    scales = np.maximum(scales, 1e-12)
    X_norm = X / scales
    # 判断是否具有分组结构
    has_groups = len(np.unique(groups)) < X.shape[1]
    if has_groups:
        w_norm = sparse_group_lasso(X_norm, y, groups)
    else:
        alpha_max = np.max(np.abs(X_norm.T @ y)) / X_norm.shape[0]
        alpha = 0.03 * alpha_max
        model = Lasso(alpha=alpha, fit_intercept=False, max_iter=3000)
        model.fit(X_norm, y)
        w_norm = model.coef_

    w_hat = w_norm / scales
    support = np.flatnonzero(w_hat)
    X_support = X[:, support]
    w_support = np.linalg.lstsq(X_support, y, rcond=None)[0]
    w_hat[support] = w_support
    return w_hat
