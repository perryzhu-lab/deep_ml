import numpy as np


def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    val = np.maximum(np.abs(w) - threshold, 0)
    return np.sign(w) * val


def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0

    for _ in range(max_iter):
        old_w = w.cop()
        error = X @ w + b - y

        grad_w = X.T @ error / n_samples
        grad_b = np.mean(error)

        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b

        w = soft_threshold(w, learning_rate * alpha)

        if np.linalg.norm(w - old_w) < tol:
            break

    return w, float(b)
