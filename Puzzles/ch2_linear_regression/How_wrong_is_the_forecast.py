def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    miss = 0
    for i in range(len(forecast)):
        miss += (forecast[i] - actual[i]) ** 2
    return miss / len(forecast)
