"""Robust central-tendency summaries."""

import numpy as np


def tukey_trimean(x):
    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)
    return (q1 + 2*q2 + q3) / 4
