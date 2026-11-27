def gradient_descent(
    X, y, weights, learning_rate, n_epochs, batch_size=1, method="batch"
):
    # 获取样本数量和特征数量
    m, n = X.shape

    # 训练 n_epochs 轮
    for _ in range(n_epochs):
        # 1. 批量梯度下降
        if method == "batch":
            y_pred = X @ weights
            error = y_pred - y
            gradient = (2 / m) * (X.T @ error)
            weights = weights - learning_rate * gradient

        # 2. 随机梯度下降
        elif method == "stochastic":
            for i in range(m):
                y_pred = X[i] @ weights
                error = y_pred - y[i]
                gradient = 2 * X[i] * error
                weights = weights - learning_rate * gradient

        # 3. 小批量梯度下降
        elif method == "mini_batch":
            for start in range(0, m, batch_size):
                end = start + batch_size

                # 获取当前批次
                X_batch = X[start:end]
                y_batch = y[start:end]
                num = len(X_batch)

                # 计算梯度并更新权重
                y_pred = X_batch @ weights
                error = y_pred - y_batch
                gradient = (2 / num) * (X_batch.T @ error)
                weights = weights - learning_rate * gradient

    return weights
