"""Cutoff estimators for continuous feature distributions."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture


def gmm_cutoff(x):
    """Compute cutoff using a 2-component Gaussian Mixture."""
    x = pd.to_numeric(x, errors="coerce").dropna().values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0).fit(x)
    proba = gmm.predict_proba(x)
    p = np.argsort(x.ravel())
    x_sorted, prob_sorted = x.ravel()[p], proba[p, 0]
    cut_idx = np.argmin(np.abs(prob_sorted - 0.5))
    cutoff = x_sorted[cut_idx]
    return cutoff, x.ravel(), None  # valleys_info=None for consistent interface

# ----- Method 2: Valley -----

def valley_cutoff(x):
    """Compute cutoff as the most relevant valley between peaks."""
    x = pd.to_numeric(x, errors="coerce").dropna().values
    xs = np.linspace(np.min(x), np.max(x), 512)
    kde = gaussian_kde(x)
    ys = kde(xs)

    peaks, _ = find_peaks(ys)
    valleys, _ = find_peaks(-ys)

    # ignore edge valleys
    edge = (xs[-1] - xs[0]) * 0.05
    valleys = [v for v in valleys if xs[0] + edge < xs[v] < xs[-1] - edge]

    # pick valley between two strongest peaks if possible
    if len(peaks) >= 2:
        top2 = np.sort(peaks[np.argsort(ys[peaks])[-2:]])
        valid_valleys = [v for v in valleys if top2[0] < v < top2[1]]
        chosen_idx = valid_valleys[np.argmin(ys[valid_valleys])] if valid_valleys else (
            valleys[np.argmin(ys[valleys])] if valleys else np.nan
        )
    else:
        chosen_idx = valleys[np.argmin(ys[valleys])] if valleys else np.nan

    cutoff = xs[chosen_idx] if not np.isnan(chosen_idx) else np.median(x)
    return cutoff, x, (xs, ys, valleys)

# ----- Method 3: Quantile -----

def quantile_cutoff(x, q=0.95):
    """Compute cutoff as a specific quantile of the data."""
    x = pd.to_numeric(x, errors="coerce").dropna().values
    cutoff = np.quantile(x, q)
    return cutoff, x, None  # valleys_info=None for consistent interface

# ----- Plot -----
