"""Secondary analyses (protocol sections 1 and 4) on the primary analysis's outer-test predictions, run at gate 3.

Tables in <output-dir>/secondary/ (p two-sided; Holm within each table that holds more than one test):
  models.csv          each model's C_strat (95% CI), trial-balanced C_strat, AUC, PR-AUC and Brier score, and its
                      dC_strat against B1 (CI, p); Holm over the ten models in MODELS. The final pipeline is listed but
                      left out of Holm: its comparison is the primary test (cgmr.primary_test).
  h3.csv              H3: Method 4 against Method 2, dC_strat (CI, p); supported when the lower bound is above 0.
  final_vs_b1.csv     the final pipeline against B1: trial-balanced C_strat and PR-AUC (bootstrap), AUC (DeLong); Holm
                      over the three; each trial's C_strat alongside, untested.
  subtypes.csv        AUC within each receptor subtype, pooled over trials, against B1 (DeLong); Holm over the known
                      subtypes; the unknown subtype untested.
  calibration.csv     per trial and overall, final pipeline and B1: Brier score, calibration intercept (slope fixed at
                      1) and slope, with 95% Wald CIs; descriptive.
  decision_curve.csv  net benefit at thresholds 0.10-0.60 for the final pipeline, B1 and treating everyone.
  subgroups.csv       age < 50 / >= 50 and race white / black / other: dC_strat against B1 (CI, p); Holm over the five.
  variability.csv     run-to-run SD of C_strat: per outer split, the SD over its inner runs of each run's validation
                      C_strat at the chosen config (B1's from the p_b1 the runs are paired with).
Bootstraps: N_BOOT resamples of patients inside trial x subtype x pCR cells (seed 0), as for the primary test.

Run: python -m cgmr.secondary           -> checks every model's outer file (each patient once, in B1's split, with B1's
                                           labels and paired prediction) without reading its predictions, counts the
                                           subgroups and writes variability.csv (inner predictions only)
     python -m cgmr.secondary --unseal  -> every table, at gate 3
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, rankdata

from .ablations import c_strat
from .common import base_args, lock_run
from .data import load_tables
from .ensemble import load, logit
from .metrics import auc, average_precision, bootstrap, bootstrap_delta, strata_key, stratified_auc, summary
from .primary_test import IDS, check, choose, final_predictions

MODELS = ['B2', 'B3', 'B5', 'B6', 'B7', 'B9', 'M2', 'M4', 'Both', 'E1']  # each against B1, Holm over these
UNTESTED_SUBTYPE = 'unknown'  # 5 patients, 2 with pCR
THRESHOLDS = np.round(np.arange(0.10, 0.605, 0.01), 2)
N_BOOT = 2000
Z = norm.ppf(0.975)


def holm(p):
    """Holm-adjusted p values over the non-missing ones; missing ones stay missing."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    order = np.flatnonzero(~np.isnan(p))
    order = order[np.argsort(p[order], kind='stable')]
    out[order] = np.minimum(1, np.maximum.accumulate((len(order) - np.arange(len(order))) * p[order]))
    return out


def delong(y, p, p_ref):
    """Paired DeLong test of AUC(p) - AUC(p_ref), in Sun and Xu's (2014) midrank form (ties count 0.5)."""
    y = np.asarray(y, int)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    v10, v01 = [], []
    for score in (np.asarray(p, float), np.asarray(p_ref, float)):
        ranks = rankdata(score)
        v10.append((ranks[pos] - rankdata(score[pos])) / n)  # share of non-pCR patients each pCR patient outranks
        v01.append(1 - (ranks[neg] - rankdata(score[neg])) / m)  # share of pCR patients outranking each non-pCR one
    c = np.array([1.0, -1.0])
    se = float(np.sqrt(c @ np.cov(v10) @ c / m + c @ np.cov(v01) @ c / n))
    a, a_ref = float(v10[0].mean()), float(v10[1].mean())
    d = a - a_ref
    z = d / se if se > 0 else (0.0 if d == 0 else np.inf)
    return {'auc': a, 'auc_ref': a_ref, 'estimate': d, 'ci_low': d - Z * se, 'ci_high': d + Z * se,
            'p': float(2 * norm.sf(abs(z)))}


def logistic_fit(y, x=None, offset=0.0):
    """Maximum-likelihood logistic regression of y on an intercept (and x) with an offset, by Newton's method: the
    coefficients and their standard errors."""
    y = np.asarray(y, float)
    design = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), x])
    beta, step = np.zeros(design.shape[1]), np.inf
    for _ in range(100):
        mu = expit(offset + design @ beta)
        info = design.T @ (design * (mu * (1 - mu))[:, None])
        if np.abs(step).max() < 1e-10:
            return beta, np.sqrt(np.diag(np.linalg.inv(info)))
        step = np.linalg.solve(info, design.T @ (y - mu))
        beta = beta + step
    raise ValueError('the calibration fit did not converge')


def calibration(y, p):
    """Brier score, calibration intercept (logit(p) as an offset, slope fixed at 1) and slope, with 95% Wald CIs."""
    z = logit(p)
    (a,), (se_a,) = logistic_fit(y, offset=z)
    (_, b), (_, se_b) = logistic_fit(y, z)
    return {'brier': float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)),
            'intercept': a, 'intercept_ci_low': a - Z * se_a, 'intercept_ci_high': a + Z * se_a,
            'slope': b, 'slope_ci_low': b - Z * se_b, 'slope_ci_high': b + Z * se_b}


def net_benefit(y, p, t):
    """Net benefit of treating the patients with p >= t: (TP - FP x t / (1 - t)) / n."""
    y, treat = np.asarray(y, int), np.asarray(p, float) >= t
    return float((np.sum(treat & (y == 1)) - np.sum(treat & (y == 0)) * t / (1 - t)) / len(y))


def trial_balanced(y, p, strata, trial):
    return float(np.mean([stratified_auc(y[trial == t], p[trial == t], strata[trial == t]) for t in np.unique(trial)]))


def subgroups(frame):
    """Each subgroup's rows; a patient without the value sits out (NaN compares false)."""
    return {'age < 50': frame.age < 50, 'age >= 50': frame.age >= 50, 'white': frame.race_white == 1,
            'black': frame.race_black == 1, 'other race': (frame.race_white == 0) & (frame.race_black == 0)}


def pairs(frame):
    """pCR / non-pCR pairs within trial x subtype, the pairs C_strat counts."""
    cells = frame.groupby(['trial', 'subtype']).pcr.agg(['sum', 'size'])
    return int((cells['sum'] * (cells['size'] - cells['sum'])).sum())


def compare(test, **row):
    return {**row, 'delta': test['estimate'], 'ci_low': test['ci_low'], 'ci_high': test['ci_high'], 'p': test['p']}


def models_table(w, n_boot):
    y, strata = w.pcr.to_numpy(), strata_key(w.trial, w.subtype)
    rows = []
    for name in ['B1', *MODELS, 'final']:
        s = summary(y, w[name], w.trial, w.subtype)
        ci = bootstrap_delta(y, w[name], None, strata, n_boot=n_boot)
        row = {'model': name, 'patients': s['patients'], 'c_strat': s['c_strat'], 'c_strat_ci_low': ci['ci_low'],
               'c_strat_ci_high': ci['ci_high'], 'c_strat_trial_balanced': s['c_strat_trial_balanced'],
               'auc': s['auc'], 'pr_auc': s['average_precision'], 'brier': s['brier']}
        rows.append(row if name == 'B1' else compare(bootstrap_delta(y, w[name], w.B1, strata, n_boot=n_boot), **row))
    table = pd.DataFrame(rows)
    return table.assign(p_holm=holm(table.p.where(table.model.isin(MODELS))))


def h3_table(w, n_boot):
    test = bootstrap_delta(w.pcr, w.M4, w.M2, strata_key(w.trial, w.subtype), n_boot=n_boot)
    return pd.DataFrame([compare(test, comparison='M4 - M2', c_strat_m4=c_strat(w, 'M4'), c_strat_m2=c_strat(w, 'M2'))
                         ]).assign(supported=lambda t: t.ci_low > 0)


def final_table(w, n_boot):
    y, f, b = w.pcr.to_numpy(), w.final.to_numpy(), w.B1.to_numpy()
    strata, trial = strata_key(w.trial, w.subtype), w.trial.to_numpy()

    def balanced(i, p):
        return trial_balanced(y[i], p[i], strata[i], trial[i])

    every = np.arange(len(y))
    rows = [compare(bootstrap(lambda i: balanced(i, f) - balanced(i, b), y, strata, n_boot),
                    measure='trial-balanced C_strat', method='bootstrap', final=balanced(every, f), b1=balanced(every, b)),
            compare(delong(y, f, b), measure='AUC', method='DeLong', final=auc(y, f), b1=auc(y, b)),
            compare(bootstrap(lambda i: average_precision(y[i], f[i]) - average_precision(y[i], b[i]), y, strata, n_boot),
                    measure='PR-AUC', method='bootstrap', final=average_precision(y, f), b1=average_precision(y, b))]
    rows += [{'measure': f'C_strat in {t}', 'method': 'untested', 'final': c_strat(part, 'final'),
              'b1': c_strat(part, 'B1'), 'delta': c_strat(part, 'final') - c_strat(part, 'B1')}
             for t, part in w.groupby('trial')]
    table = pd.DataFrame(rows)
    return table.assign(p_holm=holm(table.p))


def subtype_table(w):
    rows = []
    for subtype, part in w.groupby('subtype'):
        row = {'subtype': subtype, 'patients': len(part), 'pcr': int(part.pcr.sum()),
               'auc_final': auc(part.pcr, part.final), 'auc_b1': auc(part.pcr, part.B1)}
        rows.append(row if subtype == UNTESTED_SUBTYPE else compare(delong(part.pcr, part.final, part.B1), **row))
    table = pd.DataFrame(rows)
    return table.assign(p_holm=holm(table.p))


def calibration_table(w):
    return pd.DataFrame([{'model': name, 'trial': trial, 'patients': len(part), 'pcr_rate': part.pcr.mean(),
                          'mean_p': part[name].mean(), **calibration(part.pcr, part[name])}
                         for name in ('final', 'B1') for trial, part in [*w.groupby('trial'), ('all', w)]])


def decision_curve(w):
    return pd.DataFrame({'threshold': THRESHOLDS,
                         **{name: [net_benefit(w.pcr, w[name], t) for t in THRESHOLDS] for name in ('final', 'B1')},
                         'treat_all': [net_benefit(w.pcr, np.ones(len(w)), t) for t in THRESHOLDS]})


def subgroup_table(w, n_boot):
    rows = []
    for name, mask in subgroups(w).items():
        part = w[mask]
        test = bootstrap_delta(part.pcr, part.final, part.B1, strata_key(part.trial, part.subtype), n_boot=n_boot)
        rows.append(compare(test, subgroup=name, patients=len(part), pcr=int(part.pcr.sum()), pairs=pairs(part),
                            c_strat_final=c_strat(part, 'final'), c_strat_b1=c_strat(part, 'B1')))
    table = pd.DataFrame(rows)
    return table.assign(p_holm=holm(table.p))


def variability(runs_dir, analysis='primary'):
    """Per model and outer split, the SD over the inner runs of each run's validation C_strat at the chosen config;
    B1's from the p_b1 Method 2's runs are paired with (every runner refits the same B1 per run)."""
    rows = []
    for name in ['B1', *MODELS]:
        inner = load(runs_dir / ('M2' if name == 'B1' else name) / analysis)[0]
        column = 'p_b1' if name == 'B1' else 'p'
        for outer, part in inner.groupby('outer'):
            per_run = [c_strat(run, column) for _, run in part.groupby('run')]
            rows.append({'model': name, 'outer': str(outer), 'runs': len(per_run), 'c_strat_mean': np.mean(per_run),
                         'c_strat_sd': np.std(per_run, ddof=1)})
    table = pd.DataFrame(rows)
    mean = table.groupby('model', sort=False)[['runs', 'c_strat_mean', 'c_strat_sd']].mean().reset_index()
    return pd.concat([table, mean.assign(outer='mean')], ignore_index=True)


def main():
    parser = base_args(__doc__)
    parser.add_argument('--unseal', action='store_true', help='gate 3: read the outer predictions, write every table')
    args = parser.parse_args()
    runs, out = args.output_dir / 'runs', args.output_dir / 'secondary'
    lock_run(out, {'analysis': 'secondary', 'models': MODELS, 'unsealed': args.unseal, 'n_boot': N_BOOT})
    columns = IDS + ['p_b1'] + (['p'] if args.unseal else [])
    b1 = pd.read_csv(runs / 'B1' / 'primary' / 'predictions.csv')
    frames = {name: pd.read_csv(runs / name / 'primary' / 'predictions.csv', usecols=columns) for name in MODELS}
    frames['final'] = final_predictions(runs, choose(runs), columns)
    for frame in frames.values():
        check(frame, b1)
    cohort = load_tables(args.output_dir)[0][['pid', 'age', 'race_white', 'race_black']]
    if not set(b1.pid) <= set(cohort.pid):
        raise ValueError("patients in B1's run are missing from the cohort table")
    w = b1[IDS].merge(cohort, on='pid', how='left', validate='one_to_one')
    for name, mask in subgroups(w).items():
        print(f'{name}: {int(mask.sum())} patients, {int(w.pcr[mask].sum())} with pCR, {pairs(w[mask])} pairs')
    variability(runs).to_csv(out / 'variability.csv', index=False)
    if not args.unseal:
        print(f'checked: {len(frames)} outer files, each patient once, in B1\'s split, with B1\'s labels and paired '
              'prediction; the outer predictions were not read (--unseal at gate 3)')
        return
    w = w.assign(B1=b1.p.to_numpy(), **{n: f.set_index('pid').p.reindex(w.pid).to_numpy() for n, f in frames.items()})
    tables = {'models': models_table(w, N_BOOT), 'h3': h3_table(w, N_BOOT), 'final_vs_b1': final_table(w, N_BOOT),
              'subtypes': subtype_table(w), 'calibration': calibration_table(w), 'decision_curve': decision_curve(w),
              'subgroups': subgroup_table(w, N_BOOT)}
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    for name in ('models', 'h3', 'final_vs_b1'):
        print(tables[name].round(4).to_string(index=False))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
