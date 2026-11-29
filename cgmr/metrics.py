"""Tie-aware AUC and average precision, and the primary endpoint: pooled trial x subtype stratified concordance."""
import numpy as np
from scipy.stats import rankdata


def auc(y, p):
    """Mann-Whitney AUC with average ranks, so tied scores count 0.5."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return float('nan')
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if not y.sum():
        return float('nan')
    order = np.argsort(-p, kind='stable')
    ys, ps = y[order], p[order]
    # one precision-recall point per distinct score, so tied scores are not split arbitrarily
    ends = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tp = np.cumsum(ys)[ends]
    fp = ends + 1 - tp
    return float(np.sum(np.diff(np.r_[0, tp / y.sum()]) * tp / (tp + fp)))


def strata_key(trial, subtype):
    return np.asarray([f'{t}|{s}' for t, s in zip(trial, subtype)])


def stratified_auc(y, p, strata):
    """Concordance over pCR / non-pCR pairs formed only inside each stratum."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    strata = np.asarray(strata)
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        n_pos = int(y[m].sum())
        pairs = n_pos * (int(m.sum()) - n_pos)
        if pairs:
            num += auc(y[m], p[m]) * pairs
            den += pairs
    return num / den if den else float('nan')


def bootstrap(stat, y, strata, n_boot=2000, seed=0):
    """stat(idx) on all patients and on resamples drawn inside stratum x outcome cells (so every resample keeps the
    pair structure): the 95% percentile CI and, for a difference, the two-sided p, twice the smaller share of
    resampled values on either side of 0, with one added to counts and resamples."""
    cells = np.asarray([f'{s}|{v}' for s, v in zip(strata, y)])
    groups = [np.flatnonzero(cells == c) for c in np.unique(cells)]
    rng = np.random.default_rng(seed)
    draws = np.array([stat(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    return {'estimate': stat(np.arange(len(cells))), 'ci_low': float(lo), 'ci_high': float(hi), 'n_boot': n_boot,
            'p': min(1.0, 2 * (int(tail) + 1) / (n_boot + 1))}


def bootstrap_delta(y, p_model, p_ref, strata, n_boot=2000, seed=0):
    """Percentile CI and p for C_strat(model) - C_strat(ref); p_ref=None gives a CI for the model alone (no p)."""
    y = np.asarray(y, int)
    p_model = np.asarray(p_model, float)
    p_ref = None if p_ref is None else np.asarray(p_ref, float)
    strata = np.asarray(strata)

    def stat(idx):
        value = stratified_auc(y[idx], p_model[idx], strata[idx])
        return value if p_ref is None else value - stratified_auc(y[idx], p_ref[idx], strata[idx])

    out = bootstrap(stat, y, strata, n_boot, seed)
    if p_ref is None:
        del out['p']  # a lone C_strat is not a difference from 0
    return out


def summary(y, p, trial, subtype):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    trial = np.asarray(trial)
    strata = strata_key(trial, subtype)
    per_trial = {t: stratified_auc(y[trial == t], p[trial == t], strata[trial == t]) for t in np.unique(trial)}
    return {
        'patients': len(y), 'pcr': int(y.sum()),
        'c_strat': stratified_auc(y, p, strata),
        'c_strat_trial_balanced': float(np.mean(list(per_trial.values()))),
        'c_strat_by_trial': per_trial,
        'auc': auc(y, p),
        'auc_by_trial': {t: auc(y[trial == t], p[trial == t]) for t in np.unique(trial)},
        'average_precision': average_precision(y, p),
        'brier': float(np.mean((p - y) ** 2)),
    }
