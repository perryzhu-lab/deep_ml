def update(average, count, new_value):
    # 返回更新后的平均值
    value_sum = count * average + new_value
    return value_sum / (count + 1)
