"""B2, B3, B7 and B9: B1's clinical inputs plus imaging features, through B1's nested scheme (protocol 5.1).

Run: python -m cgmr.baselines --model B2 --geometry <output-dir>/geometry/<source>_default
     python -m cgmr.baselines --model B7 --geometry <same> --stable <output-dir>/robustness/<source>/stable_features.json
     python -m cgmr.baselines --model B3 --radiomics <output-dir>/radiomics/<source>/features.csv
     python -m cgmr.baselines --model B9 --foundation <embeddings.csv: key + one column per feature>
Writes <output-dir>/runs/<model>/<analysis>/{config.json, inner_predictions.csv, predictions.csv, selection.json}.
As for the image methods, outer-fold predictions are written but not summarised before gate 3.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .b1_clinical import GRID_C, ClinicalModel, choose_C
from .common import base_args, lock_run, save_json
from .data import load_tables, split_plan

GRID_L1 = [0.01, 0.03, 0.1, 0.3, 1.0]
SIZE = ['volume_mm3', 'max_diameter_mm']
# strictly positive dimensional features span orders of magnitude, so they enter (and are ICC-tested) on a log scale
LOG_FEATURES = {'volume_mm3', 'area_mm2', 'surface_to_volume', 'max_diameter_mm',
                'major_axis_mm', 'minor_axis_mm', 'least_axis_mm'}


def load_shape(geometry):
    shape = pd.read_csv(Path(geometry) / 'shape_features.csv', index_col='key').drop(columns='pid')
    for column in LOG_FEATURES & set(shape.columns):
        shape[column] = np.log(shape[column])
    return shape


def imaging_table(args):
    """The model's imaging columns (indexed by key), its penalty and its C grid."""
    if args.model in ('B3', 'B9'):  # B9's frozen foundation-model embeddings go through B3's LASSO
        table = pd.read_csv(args.radiomics if args.model == 'B3' else args.foundation, index_col='key')
        table = table.drop(columns='pid', errors='ignore').replace([np.inf, -np.inf], np.nan)
        return table.add_prefix('img_'), 'l1', GRID_L1
    columns = SIZE if args.model == 'B2' else json.loads(Path(args.stable).read_text())['features']
    return load_shape(args.geometry)[columns].add_prefix('img_'), 'l2', GRID_C


def run_baseline(cohort, folds, analysis, extra, penalty, grid):
    """C by pooled inner-validation log loss per outer split; the test prediction is the mean over inner runs.
    Every prediction sits beside B1's paired one (p_b1), from the same runs with B1's own C."""
    model_args = {'extra': extra, 'penalty': penalty}
    base = cohort[['pid', 'key', 'trial', 'subtype', 'pcr']]
    plan = list(split_plan(folds, analysis))
    inner, tests, selection = [], [], {}
    for outer in dict.fromkeys(o for o, *_ in plan):
        runs = [(r, tr, va, te) for o, r, tr, va, te in plan if o == outer]
        best, losses = choose_C(cohort, runs, grid, **model_args)
        c_b1, _ = choose_C(cohort, runs)
        config = f'C{best:g}'
        test_p, test_b1 = [], []
        for r, tr, va, te in runs:
            model, b1 = ClinicalModel(best, **model_args).fit(cohort[tr]), ClinicalModel(c_b1).fit(cohort[tr])
            inner.append(base[va].assign(p=model.predict(cohort[va]), p_b1=b1.predict(cohort[va]),
                                         config=config, outer=outer, run=r))
            if te is not None:
                test_p.append(model.predict(cohort[te]))
                test_b1.append(b1.predict(cohort[te]))
        selection[str(outer)] = {'chosen': config, 'C_b1': c_b1, 'inner_log_loss': losses}
        if test_p:
            tests.append(base[te].assign(p=np.mean(test_p, 0), p_b1=np.mean(test_b1, 0),
                                         analysis=analysis, outer=outer, config=config))
    predictions = pd.concat(tests).sort_values('pid').reset_index(drop=True) if tests else None
    return predictions, pd.concat(inner).reset_index(drop=True), selection


def main():
    parser = base_args(__doc__)
    parser.add_argument('--model', required=True, choices=['B2', 'B3', 'B7', 'B9'])
    parser.add_argument('--geometry', type=Path, help='B2, B7: folder holding shape_features.csv')
    parser.add_argument('--stable', type=Path, help='B7: stable_features.json from cgmr.robustness')
    parser.add_argument('--radiomics', type=Path, help='B3: features.csv from cgmr.build_radiomics')
    parser.add_argument('--foundation', type=Path, help='B9: per-patient embeddings of the frozen encoder')
    parser.add_argument('--tables-root', type=Path, default=None, help='folder holding tables/ (default: --output-dir)')
    parser.add_argument('--analysis', default='primary', choices=['primary', 'loto', 'external'])
    parser.add_argument('--trials', nargs='+', default=None, help='restrict to these trials (code tests only)')
    parser.add_argument('--name', default=None,
                        help='run folder (default: the model), e.g. B7-ISO for the 1 mm sensitivity analysis (7.5)')
    args = parser.parse_args()
    cohort, folds = load_tables(args.tables_root or args.output_dir, external=args.analysis == 'external')
    if args.trials:
        keep = cohort.trial.isin(args.trials).to_numpy()
        cohort, folds = cohort[keep].reset_index(drop=True), folds[keep].reset_index(drop=True)
    table, penalty, grid = imaging_table(args)
    cohort = cohort.join(table, on='key')
    # patients without imaging features keep B1's inputs; their imaging columns are median-imputed
    missing = int(cohort[table.columns].isna().all(axis=1).sum())
    out = args.output_dir / 'runs' / (args.name or args.model) / args.analysis
    lock_run(out, {'model': args.model, 'name': args.name, 'analysis': args.analysis, 'penalty': penalty, 'grid': grid,
                   'imaging_columns': len(table.columns), 'source': str(args.radiomics or args.foundation or args.geometry),
                   'stable': str(args.stable) if args.stable else None, 'patients': len(cohort),
                   'patients_without_imaging': missing, 'trials': args.trials})
    predictions, inner, selection = run_baseline(cohort, folds, args.analysis, list(table.columns), penalty, grid)
    if predictions is not None:
        predictions.to_csv(out / 'predictions.csv', index=False)  # sealed: not summarised before gate 3
    inner.to_csv(out / 'inner_predictions.csv', index=False)
    save_json(out / 'selection.json', selection)
    print(f'{args.model}: {len(table.columns)} imaging columns, {missing} patients without them; wrote {out}')


if __name__ == '__main__':
    main()
