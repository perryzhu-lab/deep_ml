import numpy as np


# 第 10 步：生成可复现的随机索引
def make_shuffled_indices(n_samples, seed):
    rng = np.random.RandomState(seed)
    return rng.permutation(n_samples)


# 第 11 步：划分训练集、验证集和测试集
def partition_indices(indices, train_ratio, val_ratio):
    N = len(indices)
    train_nums = int(N * train_ratio)
    val_nums = int(N * val_ratio)
    train_idx = indices[:train_nums]
    val_idx = indices[train_nums : train_nums + val_nums]
    test_idx = indices[train_nums + val_nums :]
    return train_idx, val_idx, test_idx


# 第 12 步：根据索引提取特征和标签子集
def subset_xy(X, y, indices):
    X_sub = X[indices]
    y_sub = y[indices]
    return X_sub, y_sub


# 第 21 步：生成训练集、验证集和测试集
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    dict = {}
    indices = make_shuffled_indices(len(y), seed)
    train_idx, val_idx, test_idx = partition_indices(indices, train_ratio, val_ratio)
    X_sub, y_sub = subset_xy(X, y, train_idx)
    dict["X_train"] = X_sub
    dict["y_train"] = y_sub
    X_sub, y_sub = subset_xy(X, y, val_idx)
    dict["X_val"] = X_sub
    dict["y_val"] = y_sub
    X_sub, y_sub = subset_xy(X, y, test_idx)
    dict["X_test"] = X_sub
    dict["y_test"] = y_sub
    return dict
