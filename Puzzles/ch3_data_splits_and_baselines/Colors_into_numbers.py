def encode(color, all_colors):
    # 将颜色转换为数字列表
    result = [0] * len(all_colors)
    result[all_colors.index(color)] = 1
    return result
