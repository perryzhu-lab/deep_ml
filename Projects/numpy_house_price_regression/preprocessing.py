import numpy as np


# 第 1 步：使用列均值填充 NaN
def impute_nan_with_mean(X):
    res = X.copy()
    nanmean = np.nanmean(res, axis=0)
    nanmean = np.where(np.isnan(nanmean), 0, nanmean)
    res = np.where(np.isnan(res), nanmean, res)
    return res


# 第 2 步：计算 IQR 异常值边界
def compute_iqr_bounds(X, k=1.5):
    # 计算每一列的q1和q3
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return lower, upper


# 第 3 步：按列裁剪特征矩阵
def clip_columns(X, lower, upper):
    res = np.clip(X, lower, upper)
    return res


# 第 4 步：构造比值特征
def make_ratio_feature(numerator, denominator, eps=1e-8):
    safe_denominator = denominator + eps
    return numerator / safe_denominator


# 第 5 步：向特征矩阵添加新列
def append_column(X, col):
    res = np.column_stack((X, col))
    return res


# 第 6 步：独热编码
def one_hot_encode(labels):
    categories, inverse = np.unique(labels, return_inverse=True)
    rows = np.arange(len(labels))
    matrix = np.zeros((len(labels), len(categories)), dtype=float)
    matrix[rows, inverse] = 1.0
    return matrix


# 第 7 步：计算标准化参数
def fit_standardizer(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1.0
    return (mean, std)


# 第 8 步：应用标准化
def apply_standardizer(X, mean, std):
    X_standardized = (X - mean) / std
    return X_standardized


# 第 9 步：添加偏置列
def add_bias_column(X):
    bias = np.ones(len(X))
    bias = bias.reshape(-1, 1)
    return np.concatenate((bias, X), axis=1)


# 第 19 步：准备清洗后的特征矩阵
def prepare_cleaned_features(X, iqr_k=1.5):
    X_clean = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(X_clean, iqr_k)
    res = clip_columns(X_clean, lower, upper)
    return res


# 第 20 步：组装特征矩阵
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    ratio = make_ratio_feature(X_num[:, ratio_num_idx], X_num[:, ratio_den_idx])
    new_X = append_column(X_num, ratio)
    if cat_labels is not None:
        matrix = one_hot_encode(cat_labels)
        new_X = np.hstack((new_X, matrix))
    return new_X


# 第 22 步：标准化特征并添加偏置列
def standardize_and_add_bias(splits):
    std_splits = splits.copy()
    mean, std = fit_standardizer(splits["X_train"])
    X_train = apply_standardizer(splits["X_train"], mean, std)
    X_train = add_bias_column(X_train)
    X_val = apply_standardizer(splits["X_val"], mean, std)
    X_val = add_bias_column(X_val)
    X_test = apply_standardizer(splits["X_test"], mean, std)
    X_test = add_bias_column(X_test)
    std_splits["X_train"] = X_train
    std_splits["X_val"] = X_val
    std_splits["X_test"] = X_test
    return std_splits, mean, std
