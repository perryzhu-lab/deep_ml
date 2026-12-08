import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import Lasso, LassoCV


from Projects.resampling_model_selection_regularization.subset_selection import (
    one_se_rule,
)


def ridge_model(alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model


def ridge_path(X, y, alphas):
    n_features = X.shape[1]
    w = np.zeros((len(alphas), n_features))
    for i, alpha in enumerate(alphas):
        model = ridge_model(alpha=alpha)
        model.fit(X, y)
        w[i] = model.named_steps["ridge"].coef_
    return w


def coef_norms(path):
    norm = np.linalg.norm(path, ord=2, axis=1)
    return np.round(norm, 2)


def cv_curve(make_model, X, y, values, cv):
    means = []
    ses = []

    for value in values:
        model = make_model(value)
        scores = cross_val_score(
            estimator=model, X=X, y=y, cv=cv, scoring="neg_mean_squared_error"
        )
        mse = -scores
        mean = np.mean(mse)
        s = np.std(mse, ddof=1)
        se = s / np.sqrt(len(scores))
        means.append(np.round(mean, 1))
        ses.append(np.round(se, 1))
    return (means, ses)


def choose_penalty(make_model, X, y, values, cv):
    means, ses = cv_curve(make_model=make_model, X=X, y=y, values=values, cv=cv)
    value_min = values[np.argmin(means)]
    value_1se = one_se_rule(values=values, means=means, ses=ses, prefer="larger")
    return (value_min, value_1se)


def lasso_model(alpha):
    model = make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=20000))
    return model


def lasso_path(X, y, alphas):
    n, p = X.shape
    w = np.zeros((len(alphas), p))
    for i, alpha in enumerate(alphas):
        model = lasso_model(alpha=alpha)
        model.fit(X=X, y=y)
        w[i] = model.named_steps["lasso"].coef_
    return w


def nonzero_features(coef, names, tol=1e-8):
    coef = np.asarray(coef)
    names = np.asarray(names)

    mask = np.abs(coef) > tol

    return names[mask].tolist()


def lasso_cv(X, y, cv):
    model = make_pipeline(
        StandardScaler(), LassoCV(cv=cv, max_iter=20000, random_state=0)
    )
    model.fit(X=X, y=y)
    alpha = model.named_steps["lassocv"].alpha_
    coef = model.named_steps["lassocv"].coef_
    selected = nonzero_features(coef=coef, names=X.columns)
    return (np.round(alpha, 4), selected)
