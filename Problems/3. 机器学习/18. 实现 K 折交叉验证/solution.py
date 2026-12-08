import numpy as np
from typing import List, Tuple


def k_fold_cross_validation(
    n_samples: int, k: int = 5, shuffle: bool = True
) -> List[Tuple[List[int], List[int]]]:
    ans = []

    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    folds = np.array_split(indices, k)

    for i in range(k):
        test = folds[i]
        train_folds = []
        for j in range(k):
            if j != i:
                train_folds.append(folds[j])
        train = np.concatenate(train_folds)
        ans.append((train.tolist(), test.tolist()))

    return ans
