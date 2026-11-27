def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    n = len(xs)
    xiyi = 0
    xi2 = 0
    for i in range(n):
        xiyi += xs[i] * ys[i]
        xi2 += xs[i] ** 2
    return xiyi / xi2
