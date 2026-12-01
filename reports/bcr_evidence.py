"""Supplementary evidence for the Breast Cancer Research manuscript (post hoc, descriptive; nothing refitted).

From the frozen outer-fold predictions (runs/<model>/primary) and leave-one-trial-out predictions (runs/<model>/loto):
  by_trial.csv        C_strat of every model within each trial and within each receptor subtype (last row: pair counts)
  size_dependence.csv each model's image score against tumour volume (Spearman rho within trial x subtype strata,
                      weighted by stratum size) beside its gain over B1
  size_matched.csv    C_strat over pairs that share trial, subtype AND volume tertile (size held roughly fixed),
                      every model against B1 and against B2, with bootstrap CIs
  loto_models.csv     every model under leave-one-trial-out, per held-out trial and pooled, against B1
Volume is the mesh volume of the unclosed expert geometry, the same B2 uses.

Run: python reports/bcr_evidence.py  -> <root>/paper/evidence/
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr.metrics import bootstrap_delta, strata_key, stratified_auc  # noqa: E402

MODELS = ['B1', 'B2', 'B3', 'B5', 'B6', 'B7', 'B9', 'M2', 'M4', 'Both', 'E1']
IMAGE_ONLY = {'B5', 'B6'}
TRIALS = {'duke': 'Duke', 'ispy1': 'I-SPY1', 'ispy2': 'I-SPY2'}
SUBTYPES = {'hrpos_her2neg': 'HR+/HER2-', 'her2pos': 'HER2+', 'tnbc': 'Triple-negative'}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(root, model, analysis='primary'):
    d = pd.read_csv(root / 'runs' / model / analysis / 'predictions.csv')
    return d.dropna(subset=['pcr']).sort_values('pid').reset_index(drop=True)


def ci(r):
    return f"{r['estimate']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, default=Path('C:/BDCL/outputs'))
    parser.add_argument('--n-boot', type=int, default=2000)
    args = parser.parse_args()
    out = args.root / 'paper' / 'evidence'
    out.mkdir(parents=True, exist_ok=True)
    vol = pd.read_csv(args.root / 'geometry' / 'mamamia-expert_default' / 'shape_features.csv')[['key', 'volume_mm3']]
    preds = {m: load(args.root, m).merge(vol, on='key', how='left') for m in MODELS}
    base = preds['B1']
    for m, d in preds.items():  # every file holds the same 1,427 patients in the same order, paired with B1
        assert (d.pid.to_numpy() == base.pid.to_numpy()).all(), m
    y = base.pcr.astype(int).to_numpy()
    strata = strata_key(base.trial, base.subtype)

    # 1. per trial and per subtype
    rows = []
    for m, d in preds.items():
        row = {'model': m, 'pooled': stratified_auc(y, d.p, strata)}
        for t, name in TRIALS.items():
            k = (base.trial == t).to_numpy()
            row[name] = stratified_auc(y[k], d.p.to_numpy()[k], strata[k])
        for s, name in SUBTYPES.items():
            k = (base.subtype == s).to_numpy()
            row[name] = stratified_auc(y[k], d.p.to_numpy()[k], strata[k])
        rows.append(row)
    def n_pairs(k):
        return sum(int(y[k & (strata == s)].sum()) * int((y[k & (strata == s)] == 0).sum()) for s in np.unique(strata[k]))
    every = np.ones(len(y), bool)
    rows.append({'model': 'pairs', 'pooled': n_pairs(every),
                 **{name: n_pairs((base.trial == t).to_numpy()) for t, name in TRIALS.items()},
                 **{name: n_pairs((base.subtype == s).to_numpy()) for s, name in SUBTYPES.items()}})
    pd.DataFrame(rows).to_csv(out / 'by_trial.csv', index=False, float_format='%.3f')
    # 1b. against B2 (size) within each trial and subtype, with bootstrap CIs (exploratory)
    rows = []
    for group, key, names in (('trial', base.trial, TRIALS), ('subtype', base.subtype, SUBTYPES)):
        for g, name in names.items():
            k = (key == g).to_numpy()
            for m in ['B2', 'M4', 'E1']:
                ref = 'B1' if m == 'B2' else 'B2'
                r = bootstrap_delta(y[k], preds[m].p.to_numpy()[k], preds[ref].p.to_numpy()[k], strata[k], args.n_boot)
                rows.append({'group': name, 'model': m, 'against': ref, 'delta': ci(r), 'p': r['p']})
    pd.DataFrame(rows).to_csv(out / 'by_group_vs_size.csv', index=False, float_format='%.3f')

    # 2. size dependence of each model's image score
    logv = np.log(base.volume_mm3.to_numpy())
    rows = []
    for m, d in preds.items():
        if m == 'B1':
            continue
        score = logit(d.p) if m in IMAGE_ONLY else logit(d.p) - logit(d.p_b1)
        rhos, ws = [], []
        for s in np.unique(strata):
            k = (strata == s) & np.isfinite(logv)
            if k.sum() >= 10:
                rhos.append(spearmanr(score[k], logv[k]).statistic)
                ws.append(k.sum())
        gain = stratified_auc(y, d.p, strata) - stratified_auc(y, base.p, strata)
        rows.append({'model': m, 'rho_score_volume': float(np.average(rhos, weights=ws)), 'gain_over_b1': gain})
    pd.DataFrame(rows).to_csv(out / 'size_dependence.csv', index=False, float_format='%.3f')

    # 3. size-matched pairs: strata extended by the volume tertile within each trial x subtype stratum
    keep = np.isfinite(logv)
    tert = np.full(len(base), -1)
    for s in np.unique(strata):
        k = (strata == s) & keep
        tert[k] = pd.qcut(logv[k], 3, labels=False, duplicates='drop')
    matched = np.asarray([f'{s}|{t}' for s, t in zip(strata, tert)])
    yk, mk = y[keep], matched[keep]
    rows = []
    for m in ['B2', 'B7', 'M2', 'M4', 'Both', 'E1']:
        pm = preds[m].p.to_numpy()[keep]
        vs_b1 = bootstrap_delta(yk, pm, base.p.to_numpy()[keep], mk, args.n_boot)
        vs_b2 = (bootstrap_delta(yk, pm, preds['B2'].p.to_numpy()[keep], mk, args.n_boot) if m != 'B2' else None)
        rows.append({'model': m, 'c_strat_matched': stratified_auc(yk, pm, mk),
                     'vs_b1': ci(vs_b1), 'vs_b2': ci(vs_b2) if vs_b2 else '',
                     'vs_b1_all_pairs': stratified_auc(y, preds[m].p, strata) - stratified_auc(y, base.p, strata)})
    pairs_all = sum(int(y[strata == s].sum()) * int((y[strata == s] == 0).sum()) for s in np.unique(strata))
    pairs_matched = sum(int(yk[mk == s].sum()) * int((yk[mk == s] == 0).sum()) for s in np.unique(mk))
    table = pd.DataFrame(rows)
    table.attrs = {}
    table.to_csv(out / 'size_matched.csv', index=False, float_format='%.3f')
    (out / 'size_matched_pairs.txt').write_text(
        f'patients with volume {int(keep.sum())} of {len(y)}; pairs: all {pairs_all}, size-matched {pairs_matched}; '
        f'B1 C_strat on matched pairs {stratified_auc(yk, base.p.to_numpy()[keep], mk):.3f}\n')

    # 4. every model under leave-one-trial-out (descriptive)
    rows = []
    b1_loto = load(args.root, 'B1', 'loto')[['pid', 'p']].rename(columns={'p': 'p_ref'})
    for m in [x for x in MODELS if x != 'B2']:
        d = load(args.root, m, 'loto').drop(columns='p_b1', errors='ignore').merge(b1_loto, on='pid')
        d['p_b1'] = d.p_ref
        assert len(d) == len(b1_loto), m  # every held-out patient once, paired with B1's LOTO prediction
        s = strata_key(d.trial, d.subtype)
        yy = d.pcr.astype(int).to_numpy()
        row = {'model': m}
        for t, name in TRIALS.items():
            k = (d.trial == t).to_numpy()
            row[name] = stratified_auc(yy[k], d.p.to_numpy()[k], s[k]) - stratified_auc(yy[k], d.p_b1.to_numpy()[k], s[k])
        row['pooled'] = stratified_auc(yy, d.p, s) - stratified_auc(yy, d.p_b1, s)
        row['pooled_c_strat'] = stratified_auc(yy, d.p, s)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / 'loto_models.csv', index=False, float_format='%.3f')
    print('wrote', out)


if __name__ == '__main__':
    main()
