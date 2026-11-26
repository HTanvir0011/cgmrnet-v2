"""B7's feature filter (protocol 7.4): ICC(3,1) of every shape feature between the default geometry and each
perturbation, over the robustness sample. A feature enters B7 only if its ICC is at least 0.75 under every one.

Run: python -m cgmr.robustness --default <geometry>/<source>_default --perturbed <geometry>/<source>_erode1 ...
Writes <output-dir>/robustness/<default folder name>/{icc.csv, stable_features.json}.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import load_shape
from .common import base_args, lock_run, save_json
from .data import load_tables, robustness_sample

THRESHOLD = 0.75


def icc31(a, b):
    """Two-way mixed, consistency, single-measure ICC (Shrout and Fleiss ICC(3,1)) for two ratings per subject."""
    y = np.column_stack([a, b]).astype(float)
    n, k = y.shape
    grand = y.mean()
    ss_rows = k * ((y.mean(1) - grand) ** 2).sum()
    ss_cols = n * ((y.mean(0) - grand) ** 2).sum()
    ss_err = ((y - grand) ** 2).sum() - ss_rows - ss_cols
    ms_rows, ms_err = ss_rows / (n - 1), ss_err / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_err
    return float((ms_rows - ms_err) / denominator) if denominator > 0 else float('nan')


def icc_table(default, perturbed):
    """default and each perturbed table are indexed by key; a patient missing from either side is left out."""
    rows = []
    for name, table in perturbed.items():
        both = default.merge(table, left_index=True, right_index=True, suffixes=('_d', '_p'))
        for feature in default.columns:
            pair = both[[f'{feature}_d', f'{feature}_p']].dropna()
            rows.append({'feature': feature, 'perturbation': name, 'patients': len(pair),
                         'icc': icc31(*pair.to_numpy().T) if len(pair) > 2 else float('nan')})
    return pd.DataFrame(rows)


def stable_features(icc):
    """Features whose worst ICC over the perturbations reaches the threshold (a NaN ICC fails)."""
    worst = icc.pivot(index='feature', columns='perturbation', values='icc').fillna(-np.inf).min(axis=1)
    return sorted(worst.index[worst >= THRESHOLD])


def main():
    parser = base_args(__doc__)
    parser.add_argument('--default', type=Path, required=True, help='geometry folder of the default setting')
    parser.add_argument('--perturbed', type=Path, nargs='+', required=True, help='geometry folders of the perturbations')
    args = parser.parse_args()
    cohort, _ = load_tables(args.output_dir)
    sample = cohort.key[cohort.pid.isin(robustness_sample(cohort))]
    default = load_shape(args.default)
    default = default[default.index.isin(sample)]  # the 200-patient sample, even where a folder holds everyone
    perturbed = {p.name: load_shape(p) for p in args.perturbed}
    out = args.output_dir / 'robustness' / args.default.name
    lock_run(out, {'step': 'robustness', 'default': str(args.default), 'perturbed': [str(p) for p in args.perturbed],
                   'threshold': THRESHOLD})
    icc = icc_table(default, perturbed)
    icc.to_csv(out / 'icc.csv', index=False)
    stable = stable_features(icc)
    save_json(out / 'stable_features.json', {'threshold': THRESHOLD, 'perturbations': list(perturbed),
                                             'patients': icc.groupby('perturbation').patients.max().to_dict(),
                                             'features': stable})
    print(f'{len(stable)} of {len(default.columns)} shape features have ICC >= {THRESHOLD} under every perturbation')


if __name__ == '__main__':
    main()
