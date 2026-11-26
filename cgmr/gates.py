"""Gates 1 and 2 (protocol section 9), from inner-validation predictions only; outer folds stay sealed.

Per outer split, a model's chosen config is scored on its pooled inner-validation predictions as
dC_strat = C_strat(model) - C_strat(B1's paired prediction).
  G1: go if B3, B5, B6, B7 or B9 has dC_strat > 0 in at least 3 of 5 outer splits (B9: amendment v1.1).
  G2: go if M2 (Method 1 with Method 2 bags) has dC_strat >= 0.02 in at least 3 of 5 outer splits.

Run: python -m cgmr.gates --gate 1   -> <output-dir>/gates/G1.json
"""
import json

import pandas as pd

from .common import base_args, save_json
from .metrics import strata_key, stratified_auc

GATES = {1: {'models': ['B3', 'B5', 'B6', 'B7', 'B9'], 'threshold': 0.0, 'strict': True},
         2: {'models': ['M2'], 'threshold': 0.02, 'strict': False}}
MIN_FOLDS = 3


def fold_deltas(run_dir):
    inner = pd.read_csv(run_dir / 'inner_predictions.csv')
    chosen = {k: v['chosen'] for k, v in json.loads((run_dir / 'selection.json').read_text()).items()}
    deltas = {}
    for outer, part in inner.groupby('outer'):
        part = part[part.config == chosen[str(outer)]]
        strata = strata_key(part.trial, part.subtype)
        deltas[str(outer)] = (stratified_auc(part.pcr, part.p, strata)
                              - stratified_auc(part.pcr, part.p_b1, strata))
    return deltas


def evaluate(gate, runs_dir):
    rule = GATES[gate]
    models, missing = {}, []
    for name in rule['models']:
        run_dir = runs_dir / name / 'primary'
        if not (run_dir / 'inner_predictions.csv').exists():
            missing.append(name)
            continue
        deltas = fold_deltas(run_dir)
        passed = sum(d > rule['threshold'] if rule['strict'] else d >= rule['threshold'] for d in deltas.values())
        models[name] = {'delta_c_strat': deltas, 'folds_passed': passed, 'go': passed >= MIN_FOLDS}
    if any(m['go'] for m in models.values()):
        decision = 'go'
    else:
        decision = 'incomplete' if missing else 'no-go'  # a no-go needs every model in
    return {'gate': gate, 'rule': rule, 'min_folds': MIN_FOLDS, 'decision': decision, 'missing': missing,
            'models': models}


def main():
    parser = base_args(__doc__)
    parser.add_argument('--gate', type=int, required=True, choices=sorted(GATES))
    args = parser.parse_args()
    result = evaluate(args.gate, args.output_dir / 'runs')
    save_json(args.output_dir / 'gates' / f'G{args.gate}.json', result)
    for name, m in result['models'].items():
        print(f"{name}: {m['folds_passed']} of {len(m['delta_c_strat'])} folds pass  "
              f"{({k: round(v, 3) for k, v in m['delta_c_strat'].items()})}")
    print(f"G{args.gate}: {result['decision']}" + (f" (missing {', '.join(result['missing'])})" if result['missing'] else ''))


if __name__ == '__main__':
    main()
