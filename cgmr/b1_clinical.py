"""B1: L2 logistic regression on clinical inputs, through the primary CV and LOTO plans (protocol 5.1), and the
external fit on all 1,427 that predicts NACT-Pilot (--analyses external, at gate 3).

Run: python -m cgmr.b1_clinical   -> <output-dir>/runs/B1/<analysis>/{predictions.csv,metrics.json,config.json}
The external analysis has no labels to score: its NACT-Pilot predictions are written, not summarised.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .common import base_args, lock_run, save_json
from .data import CHEMO, load_tables, split_plan
from .metrics import bootstrap_delta, strata_key, summary

FEATURES = ['age', 'race_white', 'race_black', 'hr', 'her2', 'hr_x_her2'] + CHEMO
GRID_C = [0.01, 0.1, 1.0, 10.0]


class ClinicalModel:
    """Imputation, scaling and the dropped-column list are all fit on the training part only.

    `extra` adds imaging columns for the B1-plus baselines (B2, B3, B7); `penalty='l1'` gives B3's LASSO.
    """

    def __init__(self, C, extra=(), penalty='l2'):
        self.C, self.extra, self.penalty = C, list(extra), penalty

    def _frame(self, df):
        return df.reindex(columns=FEATURES[:5] + CHEMO + self.extra).astype(float)

    def _matrix(self, df):
        x = self._frame(df).fillna(self.fill)
        x['hr_x_her2'] = x.hr * x.her2
        return x[self.columns].to_numpy()

    def fit(self, df):
        x = self._frame(df)
        self.fill = pd.concat([x[['hr', 'her2']].mode().iloc[0], x.drop(columns=['hr', 'her2']).median()])
        x = x.fillna(self.fill)
        x['hr_x_her2'] = x.hr * x.her2
        # drops columns that are all missing or constant in this training part (chemo classes, failed features)
        self.columns = [c for c in FEATURES + self.extra if x[c].notna().all() and x[c].nunique() > 1]
        m = x[self.columns].to_numpy()
        self.mean, self.std = m.mean(0), m.std(0) + 1e-9
        solver = {'penalty': 'l1', 'solver': 'liblinear', 'random_state': 0} if self.penalty == 'l1' else {}
        self.model = LogisticRegression(C=self.C, max_iter=5000, **solver).fit((m - self.mean) / self.std, df.pcr)
        return self

    def logit(self, df):
        return self.model.decision_function((self._matrix(df) - self.mean) / self.std)

    def predict(self, df):
        return self.model.predict_proba((self._matrix(df) - self.mean) / self.std)[:, 1]


def choose_C(cohort, runs, grid=GRID_C, **model_args):
    """Nested selection: pooled inner-validation log loss of one outer split's runs. Method 1 and the B1-plus
    baselines reuse it."""
    losses = {}
    for C in grid:
        y, p = [], []
        for _, tr, va, _ in runs:
            p.append(ClinicalModel(C, **model_args).fit(cohort[tr]).predict(cohort[va]))
            y.append(cohort.pcr[va])
        losses[C] = log_loss(np.concatenate(y), np.concatenate(p))
    return min(losses, key=losses.get), losses


def run(cohort, folds, analysis):
    plan = list(split_plan(folds, analysis))
    rows, chosen = [], {}
    for outer in dict.fromkeys(o for o, *_ in plan):
        runs = [(r, tr, va, te) for o, r, tr, va, te in plan if o == outer]
        best, losses = choose_C(cohort, runs)
        chosen[str(outer)] = {'C': best, 'inner_log_loss': losses}
        test = runs[0][3]
        preds = np.mean([ClinicalModel(best).fit(cohort[tr]).predict(cohort[test]) for _, tr, _, _ in runs], axis=0)
        part = cohort.loc[test, ['pid', 'key', 'trial', 'subtype', 'pcr']].assign(p=preds, analysis=analysis, outer=outer)
        rows.append(part)
    predictions = pd.concat(rows).sort_values('pid').reset_index(drop=True)
    tested = int((folds.cv_fold < 0).sum()) if analysis == 'external' else len(cohort)
    assert predictions.pid.is_unique and len(predictions) == tested
    return predictions, chosen


def main():
    parser = base_args(__doc__)
    parser.add_argument('--analyses', nargs='+', default=['primary', 'loto'], choices=['primary', 'loto', 'external'])
    args = parser.parse_args()
    for analysis in args.analyses:
        cohort, folds = load_tables(args.output_dir, external=analysis == 'external')
        out = args.output_dir / 'runs' / 'B1' / analysis
        lock_run(out, {'model': 'B1', 'analysis': analysis, 'features': FEATURES, 'grid_C': GRID_C})
        predictions, chosen = run(cohort, folds, analysis)
        predictions.to_csv(out / 'predictions.csv', index=False)
        if analysis == 'external':  # NACT-Pilot is opened once, by cgmr.h2_test at gate 3
            save_json(out / 'metrics.json', {'selected': chosen})
            print(f'external: {len(predictions)} NACT-Pilot predictions written, not summarised')
            continue
        y, p = predictions.pcr.to_numpy(), predictions.p.to_numpy()
        metrics = summary(y, p, predictions.trial, predictions.subtype)
        metrics['c_strat_ci'] = bootstrap_delta(y, p, None, strata_key(predictions.trial, predictions.subtype))
        metrics['selected'] = chosen
        save_json(out / 'metrics.json', metrics)
        ci = metrics['c_strat_ci']
        print(f"{analysis}: C_strat {metrics['c_strat']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]  "
              f"AUC {metrics['auc']:.3f}  by trial {({k: round(v, 3) for k, v in metrics['c_strat_by_trial'].items()})}")


if __name__ == '__main__':
    main()
