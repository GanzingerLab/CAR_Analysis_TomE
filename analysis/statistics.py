import numpy as np
import pandas as pd
from scipy import stats

def bootstrap_ci_median(x, n_boot=5000, ci=95, seed=42):
    """
    Compute the median and a nonparametric bootstrap confidence interval.

    The interval is estimated by resampling the data with replacement and using
    percentile bounds from the bootstrap median distribution. Missing values are
    ignored.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True)
    meds = np.median(boots, axis=1)
    lo = np.percentile(meds, (100 - ci) / 2)
    hi = np.percentile(meds, 100 - (100 - ci) / 2)
    return np.median(x), lo, hi


def geometric_mean_confidence_interval(data, confidence=0.95):
    """
    Compute the gemoetric mean and the confidence interval.
    """
    a_log = np.log(data)
    a_log_mean = np.mean(a_log)
    standard_deviation = np.std(a_log, ddof=1)
    standard_error = standard_deviation / np.sqrt(len(a_log))
    alpha = 1 - confidence
    tcrit = stats.t.ppf(1 - alpha/2, df=len(a_log) - 1)
    a_low = a_log_mean - tcrit * standard_error
    a_high = a_log_mean + tcrit * standard_error
    return np.exp(a_log_mean), np.exp(a_low), np.exp(a_high)


def signflip_permutation_pvalue(delta, n_perm=10000, seed=42, stat="median", sides="two-sided"):
    """
    Paired sign-flip permutation test for the null hypothesis that delta is
    symmetric around 0, meaning no systematic change.

    By default, the test uses the median of delta as a robust summary statistic.
    """
    rng = np.random.default_rng(seed)
    delta = np.asarray(delta, dtype=float)
    delta = delta[~np.isnan(delta)]
    if len(delta) == 0:
        return np.nan

    if stat == "median":
        obs = np.median(delta)
        stat_fn = np.median
    elif stat == "mean":
        obs = np.mean(delta)
        stat_fn = np.mean
    else:
        raise ValueError("stat must be 'median' or 'mean'")

    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(delta)), replace=True)
    perm_stats = stat_fn(signs * delta, axis=1)

    if sides == "two-sided":
        p = (np.sum(np.abs(perm_stats) >= np.abs(obs)) + 1) / (n_perm + 1)
    elif sides == "one-sided":
        p = (np.sum(perm_stats >= obs) + 1) / (n_perm + 1)
    else:
        raise ValueError("sides must be 'two-sided' or 'one-sided'")
    return p


def permutation_test_between_groups(x1, x2, n_perm=10000, seed=42, stat="median"):
    """
    Two-sided label-permutation test for a difference in location between two
    independent groups.
    """
    rng = np.random.default_rng(seed)
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]
    if len(x1) == 0 or len(x2) == 0:
        return np.nan

    if stat == "median":
        stat_fn = np.median
    elif stat == "mean":
        stat_fn = np.mean
    else:
        raise ValueError("stat must be 'median' or 'mean'")

    obs = stat_fn(x1) - stat_fn(x2)

    pooled = np.concatenate([x1, x2])
    n1 = len(x1)
    perm_stats = np.empty(n_perm, dtype=float)

    for i in range(n_perm):
        rng.shuffle(pooled)
        perm_x1 = pooled[:n1]
        perm_x2 = pooled[n1:]
        perm_stats[i] = stat_fn(perm_x1) - stat_fn(perm_x2)

    p = (np.sum(np.abs(perm_stats) >= np.abs(obs)) + 1) / (n_perm + 1)
    return p


def format_p(p):
    if pd.isna(p):
        return "p = NA"
    return f"p = {p:.3g}"


def add_bracket_with_p(ax, x1, x2, yb, h, p_text, *, lw=1, fontsize=9):
    """
    Draw a bracket from x1 to x2 at baseline yb, with height h, and place the
    p-value label above it.
    """
    ax.plot([x1, x1, x2, x2],
            [yb, yb + h, yb + h, yb],
            color="black", linewidth=lw)
    ax.text((x1 + x2) / 2,
            yb + h * 1.2,
            p_text,
            ha="center", va="bottom",
            fontsize=fontsize, color="black")
def expand_tuple_column(df, col="tmp", names=("median", "ci_low", "ci_high")):
    df[list(names)] = pd.DataFrame(df[col].tolist(), index=df.index)
    return df.drop(columns=[col])

