import numpy as np


def standout(score, class_scores):
    # 返回该成绩在班级中的突出程度
    mean = np.mean(class_scores)
    std = np.std(class_scores)
    z_score = (score - mean) / std
    return z_score
