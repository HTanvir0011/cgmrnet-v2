"""Inner-validation summary of a model's ablations (protocol section 6: descriptive; outer folds stay sealed).

For the main run and every runs/<model>-<variant>/<analysis> folder, per outer split, at the config chosen there:
C_strat on the pooled inner-validation predictions, B1's paired C_strat, and the main run's C_strat on the same rows
(H6 and S7 leave out patients without inputs, so the main run is compared on the variant's patients).

Run: python -m cgmr.ablations [--model M2]   -> <output-dir>/ablations/<model>_<analysis>_inner.csv
"""
import pandas as pd

from .common import base_args
from .ensemble import load
from .metrics import strata_key, stratified_auc


def c_strat(part, column):
    return stratified_auc(part.pcr, part[column], strata_key(part.trial, part.subtype))


def summarise(runs_dir, model, analysis='primary'):
    main = load(runs_dir / model / analysis)[0]
    rows = []
    for run_dir in [runs_dir / model, *sorted(runs_dir.glob(f'{model}-*'))]:
        if not (run_dir / analysis / 'inner_predictions.csv').exists():
            continue
        for outer, part in load(run_dir / analysis)[0].groupby('outer'):
            same = main[main.outer == outer].merge(part[['pid', 'run']], on=['pid', 'run'])
            if len(same) != len(part):
                raise ValueError(f'{run_dir.name}, outer split {outer}: rows the main run does not have')
            rows.append({'variant': run_dir.name[len(model) + 1:] or 'main', 'outer': outer,
                         'patients': part.pid.nunique(), 'c_strat': c_strat(part, 'p'),
                         'c_strat_b1': c_strat(part, 'p_b1'), 'c_strat_main': c_strat(same, 'p')})
    table = pd.DataFrame(rows)
    return table.assign(d_b1=table.c_strat - table.c_strat_b1, d_main=table.c_strat - table.c_strat_main)


def main():
    parser = base_args(__doc__)
    parser.add_argument('--model', default='M2', choices=['M2', 'M4'])
    parser.add_argument('--analysis', default='primary')
    args = parser.parse_args()
    table = summarise(args.output_dir / 'runs', args.model, args.analysis)
    out = args.output_dir / 'ablations' / f'{args.model}_{args.analysis}_inner.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.groupby('variant', sort=False).agg(
        patients=('patients', 'max'), c_strat=('c_strat', 'mean'), d_b1=('d_b1', 'mean'), d_main=('d_main', 'mean'),
        above_main=('d_main', lambda d: int((d > 0).sum()))).round(3).to_string())
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
