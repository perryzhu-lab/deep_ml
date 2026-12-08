import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression

from Projects.resampling_model_selection_regularization.regularization import cv_curve
from Projects.resampling_model_selection_regularization.subset_selection import (
    one_se_rule,
)


def pcr_model(n_components):
    model = make_pipeline(
        StandardScaler(), PCA(n_components=n_components), LinearRegression()
    )
    return model


def explained_variance(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X=X)
    pca = PCA()
    pca.fit(X_scaled)

    var = pca.explained_variance_ratio_

    return np.round(np.cumsum(var), 3)


def pcr_curve(X, y, cv):
    n, p = X.shape
    components = list(range(1, p + 1))
    means, ses = cv_curve(make_model=pcr_model, X=X, y=y, values=components, cv=cv)
    return components, means, ses


def pls_model(n_components):
    model = PLSRegression(n_components=n_components, scale=True)
    return model


def pls_curve(X, y, cv):
    n, p = X.shape
    components = list(range(1, p + 1))
    means, ses = cv_curve(make_model=pls_model, X=X, y=y, values=components, cv=cv)
    return components, means, ses


def pls_predict(model, X):
    y_pred = model.predict(X)
    return y_pred.flatten()


def best_components(components, means, ses):
    i_min = np.argmin(means)
    m_min = components[i_min]
    m_1se = one_se_rule(components, means, ses, prefer="smaller")
    return m_min, m_1se
