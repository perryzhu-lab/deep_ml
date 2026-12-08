import argparse
import time
import numpy as np
from threadpoolctl import threadpool_limits
from solution import recover


# 生成测试数据
def make_case(kind, N, D, k, snr_db, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D)) / np.sqrt(N)
    groups = np.arange(D)
    w_true = np.zeros(D)

    # 相邻特征相关
    if kind == "neighbors":
        rho = 0.8
        for j in range(1, D):
            X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * X[:, j]

    # 共享潜在因子
    elif kind == "factors":
        A = rng.standard_normal((N, 16)) / np.sqrt(N)
        B = rng.standard_normal((16, D)) / 4
        X = 0.6 * X + 0.8 * (A @ B)

    # 列尺度不一致
    elif kind == "unequal_scales":
        X *= np.exp(rng.uniform(-np.log(5), np.log(5), D))

    # 稀疏分组
    if kind == "sparse_groups":
        size = 32
        groups = np.arange(D) // size
        active = rng.choice(D // size, size=6, replace=False)

        support = np.concatenate(
            [
                g * size + rng.choice(size, size=k // len(active), replace=False)
                for g in active
            ]
        )

    # 可压缩信号
    elif kind == "compressible":
        w_true[rng.permutation(D)] = rng.choice([-1, 1], D) / np.arange(1, D + 1) ** 1.2
        support = None

    # 普通稀疏信号
    else:
        support = rng.choice(D, size=k, replace=False)

    # 生成真实非零权重
    if support is not None:
        w_true[support] = rng.choice([-1, 1], len(support)) * rng.uniform(
            0.5, 1.5, len(support)
        )

    # 生成观测值及噪声
    signal = X @ w_true
    noise = rng.standard_normal(N)

    noise *= np.linalg.norm(signal) / (np.linalg.norm(noise) * 10 ** (snr_db / 20))

    y = signal + noise

    return X, y, groups, w_true


# 计算恢复 SNR
def recovery_snr(w_true, w_hat):
    error = np.linalg.norm(w_true - w_hat) ** 2

    if error == 0:
        return 60.0

    return float(np.clip(10 * np.log10(np.linalg.norm(w_true) ** 2 / error), 0, 60))


# 测试参数
# 场景名称, N, D, 非零数量, 观测信噪比(dB)
# 以下参数为自行设计，并非 DeepML 隐藏测试数据
CASES = [
    ("sparse_groups", 600, 4096, 72, 30),
    ("gaussian", 500, 2048, 60, 35),
    ("many_nonzeros", 1024, 4096, 250, 35),
    ("few_measurements", 300, 4096, 100, 35),
    ("neighbors", 500, 2048, 60, 35),
    ("factors", 500, 2048, 60, 35),
    ("unequal_scales", 500, 2048, 60, 30),
    ("heavy_noise", 1024, 4096, 150, 12),
    ("compressible", 512, 2048, None, 30),
]


# 执行测试
def run_tests(cases, seeds):
    scores = []

    print(
        f"{'Case':<20} "
        f"{'Seed':>5} "
        f"{'SNR(dB)':>9} "
        f"{'True NNZ':>9} "
        f"{'Pred NNZ':>9} "
        f"{'Time(s)':>9}"
    )

    for kind, N, D, k, snr_db in cases:
        for seed in seeds:
            # 生成数据
            X, y, groups, w_true = make_case(kind, N, D, k, snr_db, seed)

            # 运行算法并计时
            start = time.perf_counter()
            w_hat = np.asarray(recover(X, y, groups))
            elapsed = time.perf_counter() - start

            # 检查输出是否合法
            if w_hat.shape != (D,) or not np.all(np.isfinite(w_hat)):
                raise ValueError(f"{kind}: invalid output shape or nonfinite values")

            # 计算得分
            score = recovery_snr(w_true, w_hat)
            scores.append(score)

            # 输出结果
            print(
                f"{kind:<20} "
                f"{seed:>5} "
                f"{score:>9.2f} "
                f"{np.count_nonzero(w_true):>9} "
                f"{np.count_nonzero(w_hat):>9} "
                f"{elapsed:>9.3f}",
                flush=True,
            )

    print(f"\nLocal mean SNR: {np.mean(scores):.3f} dB")


# 程序入口
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case", default="all", choices=["all"] + [c[0] for c in CASES]
    )

    parser.add_argument("--seeds", nargs="+", type=int, default=[66])

    args = parser.parse_args()

    cases = CASES if args.case == "all" else [c for c in CASES if c[0] == args.case]

    # 限制 BLAS 线程数量，减少线程调度开销
    with threadpool_limits(limits=2):
        run_tests(cases, args.seeds)
