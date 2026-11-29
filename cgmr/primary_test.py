"""The primary test (protocol section 4) on the final pipeline (section 5.5), run at gate 3 (section 9).

Final pipeline: in each outer split, the candidate with the best pooled inner-validation C_strat among Method 2,
Method 4, Both and E1, each at the config it chose there; a tie goes to the first in that order. Primary test:
dC_strat = C_strat(final pipeline) - C_strat(B1) over the pooled outer-test predictions, each split's from the
candidate chosen there, against B1's own run (which must match the final pipeline's paired p_b1). 95% percentile CI
from 2,000 patient resamples inside trial x subtype x pCR cells (seed 0). Success: the lower bound is above 0;
clinically meaningful: dC_strat >= 0.03; informative null: the upper bound is below 0.03; inconclusive: the CI
covers both 0 and 0.03.

Run: python -m cgmr.primary_test           -> the choice, from inner predictions only, and a check that the chosen
                                               outer files hold every patient once, in B1's split, with B1's labels
                                               and paired prediction; their p column is never read
     python -m cgmr.primary_test --unseal  -> the test itself, at gate 3
Writes <output-dir>/primary_test/{config.json, final_pipeline.json} and, with --unseal, predictions.csv and
primary_test.json.
"""
import numpy as np
import pandas as pd

from .ablations import c_strat
from .common import base_args, lock_run, save_json
from .ensemble import load, logit
from .metrics import bootstrap_delta, strata_key, summary

CANDIDATES = ['M2', 'M4', 'Both', 'E1']  # the protocol's order, which settles a tie
IDS = ['pid', 'key', 'trial', 'subtype', 'pcr', 'outer']
MEANINGFUL = 0.03
N_BOOT = 2000


def choose(runs_dir, analysis='primary'):
    """Per outer split: each candidate's pooled inner-validation C_strat at its chosen config, and the best."""
    missing = [n for n in CANDIDATES if not (runs_dir / n / analysis / 'inner_predictions.csv').exists()]
    if missing:
        raise SystemExit(f"the final pipeline chooses among all four candidates; not run yet: {', '.join(missing)}")
    inner = {n: load(runs_dir / n / analysis)[0] for n in CANDIDATES}
    rows = {n: set(map(tuple, f[['outer', 'run', 'pid']].astype(str).to_numpy())) for n, f in inner.items()}
    if any(r != rows[CANDIDATES[0]] for r in rows.values()):
        raise ValueError('the candidates were not validated on the same patients and runs')
    selection = {}
    for outer in sorted(inner[CANDIDATES[0]].outer.unique()):
        scores = {n: c_strat(f[f.outer == outer], 'p') for n, f in inner.items()}
        if any(np.isnan(v) for v in scores.values()):
            raise ValueError(f'outer split {outer}: undefined inner C_strat {scores}')
        first, second = sorted(scores.values(), reverse=True)[:2]
        selection[str(outer)] = {'chosen': max(scores, key=scores.get), 'margin': first - second,
                                 'inner_c_strat': scores}
    return selection


def final_predictions(runs_dir, selection, columns, analysis='primary'):
    """The final pipeline's outer-test rows: each split's from the candidate chosen there."""
    parts = []
    for outer, choice in selection.items():
        test = pd.read_csv(runs_dir / choice['chosen'] / analysis / 'predictions.csv', usecols=columns)
        parts.append(test[test.outer.astype(str) == outer].assign(model=choice['chosen']))
    return pd.concat(parts, ignore_index=True)


def check(final, b1):
    """Every patient once, in the outer split and with the labels B1's run gives them, paired with its prediction."""
    if not final.pid.is_unique or set(final.pid) != set(b1.pid):
        raise ValueError('the final pipeline does not hold every patient exactly once')
    ref = b1.set_index('pid').loc[final.pid]
    # NACT-Pilot has no label on either side; pandas 3 keeps a missing value missing in str columns
    mine, theirs = (f[IDS[1:]].astype(str).fillna('') for f in (final.set_index('pid'), ref))
    same = (mine == theirs).all()
    if not same.all():
        raise ValueError(f"the final pipeline and B1's run disagree on {', '.join(same.index[~same])}")
    gap = np.abs(logit(final.p_b1) - logit(ref.p)).max()
    if gap > 1e-4:  # every model is paired with B1's own per-run fits (protocol 5.2)
        raise ValueError(f"the final pipeline is not paired with B1's run (max logit gap {gap:.2g})")


def primary_test(final, b1, n_boot=N_BOOT):
    ref = b1.set_index('pid').loc[final.pid, 'p'].to_numpy()
    y, strata = final.pcr.to_numpy(), strata_key(final.trial, final.subtype)
    delta = bootstrap_delta(y, final.p, ref, strata, n_boot=n_boot, seed=0)
    return {'delta_c_strat': delta, 'success': delta['ci_low'] > 0, 'meaningful': delta['estimate'] >= MEANINGFUL,
            'informative_null': delta['ci_high'] < MEANINGFUL,
            'inconclusive': delta['ci_low'] <= 0 and delta['ci_high'] >= MEANINGFUL,
            'final': summary(y, final.p, final.trial, final.subtype), 'b1': summary(y, ref, final.trial, final.subtype)}


def main():
    parser = base_args(__doc__)
    parser.add_argument('--unseal', action='store_true', help='gate 3: read the outer predictions and run the test')
    args = parser.parse_args()
    runs, out = args.output_dir / 'runs', args.output_dir / 'primary_test'
    lock_run(out, {'test': 'primary', 'candidates': CANDIDATES, 'unsealed': args.unseal, 'n_boot': N_BOOT})
    selection = choose(runs)
    save_json(out / 'final_pipeline.json', selection)
    for outer, s in selection.items():
        print(f"split {outer}: {s['chosen']} by {s['margin']:.4f}  "
              f"{({n: round(v, 4) for n, v in s['inner_c_strat'].items()})}")
    b1 = pd.read_csv(runs / 'B1' / 'primary' / 'predictions.csv')
    final = final_predictions(runs, selection, IDS + ['p_b1'] + (['p'] if args.unseal else []))
    check(final, b1)
    if not args.unseal:
        print(f"checked: {len(final)} patients, each once, in B1's split, with B1's labels and paired prediction; "
              'the outer predictions were not read (--unseal at gate 3)')
        return
    final.to_csv(out / 'predictions.csv', index=False)
    result = primary_test(final, b1)
    save_json(out / 'primary_test.json', result)
    d = result['delta_c_strat']
    print(f"C_strat {result['final']['c_strat']:.3f} vs B1 {result['b1']['c_strat']:.3f}: dC_strat "
          f"{d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
          + ', '.join(k for k in ('success', 'meaningful', 'informative_null', 'inconclusive') if result[k]))


if __name__ == '__main__':
    main()
