import numpy as np


def rescale(known, listings):
    known_mean = np.mean(known, axis=0)
    known_std = np.std(known, axis=0)
    known_standardized = (known - known_mean) / known_std
    listings_standardized = (listings - known_mean) / known_std
    return known_standardized, listings_standardized
