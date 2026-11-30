"""Gate-3 readings written after the freeze (DECISIONS, 2026-11-30). Descriptive; kept outside cgmr/ so the frozen
code hash (17184e42, tag gate3) stays as it is for the runs that follow.

1. Ablations (protocol 6) and the trial-leakage variants (7.5) on the outer folds, as DECISIONS promised for gate 3:
   per run, the C_strat of its pooled outer predictions, its gain over its own paired B1 prediction, and its
   difference from its reference run on the same patients, with a 95% CI from the study's bootstrap (no p, no test).
   References as in the inner summary (cgmr.ablations): Method 2's variants against Method 2; Method 4's against A3
   (lambda = 0, as they were fit) and A3 against Method 4; B7-ISO against B7; E1-A3 against E1, E1-ISO and E1-REF
   against E1 and E1-A3.
2. The reading against B2 (gate 1: tumour size alone added as much as the shape set): the final pipeline, E1, Both,
   Method 4 and B7 against B2 on the outer folds, with the same bootstrap. Post hoc.

Run: python reports/gate3_readings.py  -> <output-dir>/gate3/{config.json, ablations_outer.csv, against_b2.csv}
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr.common import base_args, lock_run  # noqa: E402
from cgmr.metrics import bootstrap_delta, strata_key, stratified_auc  # noqa: E402
from cgmr.primary_test import IDS, choose, final_predictions  # noqa: E402

N_BOOT = 2000
MAIN = ['M2', 'M4', 'B7', 'E1']


def references(name):
    model = name.split('-')[0]
    return {'M2': ['M2'], 'M4': ['M4'] if name == 'M4-A3' else ['M4-A3'], 'B7': ['B7'],
            'E1': ['E1'] if name == 'E1-A3' else ['E1', 'E1-A3']}[model]


def c_strat(frame, column='p'):
    return stratified_auc(frame.pcr, frame[column], strata_key(frame.trial, frame.subtype))


def versus(frame, other, n_boot):
    """The difference p - p_other on the frame's patients, with its 95% CI (no p: descriptive)."""
    pair = frame.merge(other[['pid', 'p']].rename(columns={'p': 'p_other'}), on='pid', how='left', validate='1:1')
    if pair.p_other.isna().any():
        raise ValueError('the reference run lacks some of the patients')
    d = bootstrap_delta(pair.pcr, pair.p, pair.p_other, strata_key(pair.trial, pair.subtype), n_boot=n_boot)
    return {'delta': d['estimate'], 'ci_low': d['ci_low'], 'ci_high': d['ci_high']}


def ablations(runs, n_boot):
    read = {}
    for folder in sorted(runs.iterdir()):
        file = folder / 'primary' / 'predictions.csv'
        if folder.name.split('-')[0] in MAIN and file.exists():
            read[folder.name] = pd.read_csv(file)
    rows = []
    for name, frame in read.items():
        base = {'run': name, 'patients': len(frame), 'pcr': int(frame.pcr.sum()), 'c_strat': c_strat(frame),
                'gain_over_b1': c_strat(frame) - c_strat(frame, 'p_b1')}
        if name in MAIN:
            rows.append(dict(base, reference=''))
            continue
        for ref in references(name):
            rows.append(dict(base, reference=ref, **versus(frame, read[ref], n_boot)))
    return pd.DataFrame(rows)


def against_b2(runs, n_boot):
    final = final_predictions(runs, choose(runs), IDS + ['p'])
    b2 = pd.read_csv(runs / 'B2' / 'primary' / 'predictions.csv')
    frames = {'final': final, **{n: pd.read_csv(runs / n / 'primary' / 'predictions.csv') for n in
                                 ('E1', 'Both', 'M4', 'B7')}}
    return pd.DataFrame([{'model': n, 'c_strat': c_strat(f), 'c_strat_b2': c_strat(b2), **versus(f, b2, n_boot)}
                         for n, f in frames.items()])


def main():
    args = base_args(__doc__).parse_args()
    runs, out = args.output_dir / 'runs', args.output_dir / 'gate3'
    lock_run(out, {'readings': 'gate3, after the freeze', 'n_boot': N_BOOT})
    for name, table in {'ablations_outer': ablations(runs, N_BOOT), 'against_b2': against_b2(runs, N_BOOT)}.items():
        table.to_csv(out / f'{name}.csv', index=False)
        print(table.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
