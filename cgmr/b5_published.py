"""The B5 consistency check (DECISIONS, 2026-11-30): does the retrained B5 match the published BreastDCEDL pCR ViT?

Compared on the study patients that BreastDCEDL held out from training (`test` 1 or 2 in its metadata; 0 is its
training split): the authors' released per-patient scores (BreastDCEDL_vit_pcr_predictions.csv, DL_pred_pcr_mean,
the mean of the slices' pCR probabilities) against B5's inner-validation predictions, each patient's mean over the
inner runs that validated it. Both are image only. Measures: pooled AUC (the paper's), AUC per trial, C_strat, and
the same in I-SPY2's HR+/HER2- patients (the paper's headline subgroup), with 95% percentile CIs from N_BOOT
resamples inside trial x subtype x pCR cells (seed 0), and the paired differences published - retrained. The same
measures on BreastDCEDL's training split are listed for reference. Descriptive: B5 stays as frozen (protocol 5.1).

Run: python -m cgmr.b5_published --published <BreastDCEDL_vit_pcr_predictions.csv>
Writes <output-dir>/b5_published/{config.json, scores.csv, b5_published.json}.
"""
import hashlib
from pathlib import Path

import pandas as pd

from .common import base_args, lock_run, save_json
from .data import load_tables
from .metrics import auc, bootstrap, bootstrap_delta, strata_key

HELD_OUT = [1, 2]  # BreastDCEDL's `test` values outside its training split (0)
N_BOOT = 2000


def scores(cohort, metadata, published, b5_inner):
    """One row per study patient: BreastDCEDL's split flag, the authors' score and B5's mean inner prediction."""
    frame = cohort[['pid', 'trial', 'subtype', 'pcr']].merge(metadata[['pid', 'test']], on='pid', how='left',
                                                             validate='one_to_one')
    frame = frame.merge(published[['pid', 'DL_pred_pcr_mean']].rename(columns={'DL_pred_pcr_mean': 'published'}),
                        on='pid', how='left', validate='one_to_one')
    frame = frame.join(b5_inner.groupby('pid').p.mean().rename('retrained'), on='pid')
    missing = frame[['test', 'published', 'retrained']].isna().sum()
    if missing.any():
        raise ValueError(f'patients without a split flag or a score: {missing[missing > 0].to_dict()}')
    return frame


def measures(frame, n_boot=N_BOOT):
    """Pooled AUC and C_strat with CIs for both scores, AUC per trial, and the paired differences."""
    y, trial, strata = frame.pcr.to_numpy(), frame.trial.to_numpy(), strata_key(frame.trial, frame.subtype)
    pub, ret = frame.published.to_numpy(), frame.retrained.to_numpy()
    out = {'patients': len(frame), 'pcr': int(y.sum())}
    for name, p in (('published', pub), ('retrained', ret)):
        a = bootstrap(lambda i, p=p: auc(y[i], p[i]), y, strata, n_boot)
        del a['p']  # a lone AUC is not a difference from 0
        out[name] = {'auc': a, 'c_strat': bootstrap_delta(y, p, None, strata, n_boot),
                     'auc_by_trial': {t: auc(y[trial == t], p[trial == t]) for t in sorted(set(trial))}}
    out['published_minus_retrained'] = {
        'auc': bootstrap(lambda i: auc(y[i], pub[i]) - auc(y[i], ret[i]), y, strata, n_boot),
        'c_strat': bootstrap_delta(y, pub, ret, strata, n_boot)}
    return out


def main():
    parser = base_args(__doc__)
    parser.add_argument('--published', type=Path, required=True, help="the authors' BreastDCEDL_vit_pcr_predictions.csv")
    parser.add_argument('--metadata', type=Path, default=None, help='BreastDCEDL metadata with its `test` column '
                        '(default: <data-root>/BreastDCEDL_metadata_min_crop.csv)')
    args = parser.parse_args()
    metadata = args.metadata or args.data_root / 'BreastDCEDL_metadata_min_crop.csv'
    out = args.output_dir / 'b5_published'
    lock_run(out, {'check': 'b5_published', 'published': str(args.published), 'metadata': str(metadata),
                   'published_sha256': hashlib.sha256(args.published.read_bytes()).hexdigest(),
                   'held_out': HELD_OUT, 'n_boot': N_BOOT})
    frame = scores(load_tables(args.output_dir)[0], pd.read_csv(metadata, usecols=['pid', 'test']),
                   pd.read_csv(args.published),
                   pd.read_csv(args.output_dir / 'runs' / 'B5' / 'primary' / 'inner_predictions.csv',
                               usecols=['pid', 'p']))
    frame.to_csv(out / 'scores.csv', index=False)
    held = frame[frame.test.isin(HELD_OUT)]
    headline = held[(held.trial == 'ispy2') & (held.subtype == 'hrpos_her2neg')]
    result = {'held_out': measures(held, N_BOOT), 'held_out_ispy2_hrpos_her2neg': measures(headline, N_BOOT),
              'training_split': measures(frame[frame.test == 0], N_BOOT)}
    save_json(out / 'b5_published.json', result)
    for part, r in result.items():
        d = r['published_minus_retrained']['auc']
        print(f"{part}: {r['patients']} patients ({r['pcr']} pCR)  AUC published {r['published']['auc']['estimate']:.3f} "
              f"[{r['published']['auc']['ci_low']:.3f}, {r['published']['auc']['ci_high']:.3f}], retrained "
              f"{r['retrained']['auc']['estimate']:.3f} [{r['retrained']['auc']['ci_low']:.3f}, "
              f"{r['retrained']['auc']['ci_high']:.3f}], difference {d['estimate']:+.3f} [{d['ci_low']:+.3f}, "
              f"{d['ci_high']:+.3f}]  C_strat published {r['published']['c_strat']['estimate']:.3f}, retrained "
              f"{r['retrained']['c_strat']['estimate']:.3f}")


if __name__ == '__main__':
    main()
