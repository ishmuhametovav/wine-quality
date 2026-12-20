"""PSI and two-sample Kolmogorov–Smirnov statistic on training-reference bins."""

import numpy as np
from scipy.stats import ks_2samp

from src.lab5.config import FEATURES


def psi(real, synthetic):
    # Quantile bins are defined only from real train; repeated edges are removed.
    edges = np.unique(np.quantile(real, np.linspace(0, 1, 11)))
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    counts_r = np.histogram(real, bins=edges)[0] + 0.5
    counts_s = np.histogram(synthetic, bins=edges)[0] + 0.5
    p, q = counts_r / counts_r.sum(), counts_s / counts_s.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def compare(real, synthetic, mode, run_id=""):
    rows = []
    for feature in FEATURES:
        r, s = real[feature].to_numpy(), synthetic[feature].to_numpy()
        value_psi = psi(r, s)
        value_ks = float(ks_2samp(r, s, method="asymp").statistic)
        if mode == "similar":
            passed = value_psi <= 0.1 or value_ks <= 0.1
        else:
            passed = value_psi >= 0.2
        rows.append({
            "mode": mode, "feature": feature, "real_mean": float(r.mean()),
            "synthetic_mean": float(s.mean()), "psi": value_psi, "ks": value_ks,
            "criterion_met": bool(passed), "run_id": run_id,
        })
    return rows
