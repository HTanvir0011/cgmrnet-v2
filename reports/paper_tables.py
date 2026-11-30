"""The paper's tables (protocol section 10), from the frozen analyses' outputs; nothing is refitted or re-tested.

  1 cohort            per trial and NACT-Pilot: patients, pCR, age, race, subtype, chemotherapy classes
  2 models            every model against B1 on the outer folds (secondary/models.csv; the final pipeline's row takes
                      the primary test's CI and p, as DECISIONS fixes)
  3 ablations         ablations and trial-leakage variants on the outer folds (gate3/ablations_outer.csv)
  4 loto              LOTO's test per held-out trial and pooled (h2/loto)
  5 nact_pilot        NACT-Pilot's descriptive comparison (h2/external)
  6 segmentation      automatic against expert masks per trial (quality/mamamia-auto)

NACT-Pilot's pCR count comes from h2_test's output; its label file is not read here.
Run: python reports/paper_tables.py  -> <output-dir>/paper/tables/{<name>.csv, tables.md}
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmr.common import base_args  # noqa: E402
from cgmr.data import load_tables  # noqa: E402

TRIALS = {'duke': 'Duke', 'ispy1': 'I-SPY1', 'ispy2': 'I-SPY2', 'nact': 'NACT-Pilot'}
SUBTYPES = {'hrpos_her2neg': 'HR+/HER2-', 'her2pos': 'HER2+', 'tnbc': 'Triple-negative', 'unknown': 'Unknown'}
CHEMO = {'chemo_anthra_taxane': 'Anthracycline or taxane', 'chemo_anti_her2': 'Anti-HER2',
         'chemo_platinum_parp': 'Platinum or PARP inhibitor', 'chemo_immunotherapy': 'Immunotherapy',
         'chemo_other_targeted': 'Other targeted'}
RECORDED = {'duke': ['chemo_anti_her2'], 'ispy1': []}  # chemotherapy classes MAMA-MIA's table records per trial
MODELS = {'B1':'B1 clinical model', 'B2': 'B2 clinical + tumour size', 'B3': 'B3 clinical + radiomics',
          'B5': 'B5 2D ViT (published method, retrained)', 'B6': 'B6 3D ResNet', 'B7': 'B7 clinical + 3D shape',
          'B9': 'B9 clinical + MRI-CORE features', 'M2': 'Method 2 (habitats and shells)',
          'M4': 'Method 4 (kinetic surface profiles)', 'Both': 'Both (Methods 2 and 4)', 'E1': 'E1 stacked ensemble',
          'final': 'Final pipeline (E1 in every split)'}
RUNS = {'M2-A1': 'Method 2, A1 concatenation fusion', 'M2-A2': 'Method 2, A2 no FiLM', 'M2-A3': 'Method 2, A3 lambda 0',
        'M2-A4': 'Method 2, A4 image score alone', 'M2-A5': 'Method 2, A5 clinical model trained jointly',
        'M2-H2': 'Method 2, H2 habitats only', 'M2-H3': 'Method 2, H3 shells only', 'M2-H5-k2': 'Method 2, H5 k = 2',
        'M2-H5-k4': 'Method 2, H5 k = 4', 'M2-H6-mamamia-auto_default': 'Method 2, H6 automatic masks',
        'M4-A1': 'Method 4, A1 concatenation fusion', 'M4-A2': 'Method 4, A2 no FiLM', 'M4-A3': 'Method 4, A3 lambda 0',
        'M4-A4': 'Method 4, A4 image score alone', 'M4-A5': 'Method 4, A5 clinical model trained jointly',
        'M4-S1': 'Method 4, S1 geometry only', 'M4-S2': 'Method 4, S2 kinetics at the surface only',
        'M4-S3': 'Method 4, S3 inner rim', 'M4-S4': 'Method 4, S4 outer band',
        'M4-S6-mamamia-expert_remesh07_close2': 'Method 4, S6 remesh 0.7 mm',
        'M4-S6-mamamia-expert_remesh15_close2': 'Method 4, S6 remesh 1.5 mm',
        'M4-S6-mamamia-expert_smooth30_close2': 'Method 4, S6 30 smoothing steps',
        'M4-S7-mamamia-auto_default_close2': 'Method 4, S7 automatic masks',
        'B7-ISO': 'B7, 1 mm geometry (7.5)', 'M4-ISO-mamamia-expert_iso1mm_close2': 'Method 4, 1 mm geometry (7.5)',
        'M2-REF': 'Method 2, reference-normalised kinetics (7.5)', 'M4-REF': 'Method 4, reference-normalised kinetics (7.5)',
        'E1-A3': 'E1 with Method 4 at lambda 0', 'E1-ISO': 'E1 with the 1 mm variants (7.5)',
        'E1-REF': 'E1 with the reference-normalised variants (7.5)'}


def n_pct(n, total):
    return f'{n} ({100 * n / total:.0f}%)'


def ci(est, lo, hi, signed=True):
    f = '{:+.3f}' if signed else '{:.3f}'
    return f'{f.format(est)} ({f.format(lo)} to {f.format(hi)})'


def cohort_table(root, h2):
    study = load_tables(root)[0]
    nact = pd.read_csv(root / 'tables' / 'external.csv').assign(trial='nact')
    rows = {}
    for trial, part in pd.concat([study, nact], ignore_index=True).groupby('trial'):
        n = len(part)
        pcr = int(part.pcr.sum()) if trial != 'nact' else h2['final']['pcr']
        age = part.age.dropna()
        white, black = part.race_white == 1, part.race_black == 1
        other = (part.race_white == 0) & (part.race_black == 0)
        col = {'Patients': str(n), 'pCR': n_pct(pcr, n),
               'Age, median (IQR)': f'{age.median():.0f} ({age.quantile(.25):.0f}-{age.quantile(.75):.0f})',
               'Age missing': str(n - len(age)), 'Race white': n_pct(int(white.sum()), n),
               'Race black': n_pct(int(black.sum()), n), 'Race other': n_pct(int(other.sum()), n),
               'Race missing': str(int(part.race_white.isna().sum()))}
        col.update({f'Subtype {label}': n_pct(int((part.subtype == s).sum()), n) for s, label in SUBTYPES.items()})
        recorded = RECORDED.get(trial, list(CHEMO))  # DECISIONS: Duke records anti-HER2 only, I-SPY1 no agents
        col.update({label: n_pct(int((part[c] == 1).sum()), n) if c in recorded else 'not recorded'
                    for c, label in CHEMO.items()})
        rows[TRIALS[trial]] = col
    return pd.DataFrame(rows)[list(TRIALS.values())].rename_axis('').reset_index()


def models_table(root):
    t = pd.read_csv(root / 'secondary' / 'models.csv')
    primary = json.loads((root / 'primary_test' / 'primary_test.json').read_text())['delta_c_strat']
    final = t.model == 'final'
    t.loc[final, ['delta', 'ci_low', 'ci_high', 'p']] = [primary[k] for k in ('estimate', 'ci_low', 'ci_high', 'p')]
    return pd.DataFrame({
        'Model': t.model.map(MODELS),
        'C_strat (95% CI)': [ci(r.c_strat, r.c_strat_ci_low, r.c_strat_ci_high, False) for r in t.itertuples()],
        'Trial-balanced C_strat': t.c_strat_trial_balanced.map('{:.3f}'.format), 'AUC': t.auc.map('{:.3f}'.format),
        'PR-AUC': t.pr_auc.map('{:.3f}'.format), 'Brier': t.brier.map('{:.3f}'.format),
        'dC_strat vs B1 (95% CI)': ['' if pd.isna(r.delta) else ci(r.delta, r.ci_low, r.ci_high) for r in t.itertuples()],
        'p (Holm)': ['' if pd.isna(r.p) else (f'{r.p:.3f}' + ('' if pd.isna(r.p_holm) else f' ({r.p_holm:.3f})'))
                     for r in t.itertuples()]})


def ablations_table(root):
    t = pd.read_csv(root / 'gate3' / 'ablations_outer.csv')
    t = t[t.reference.notna() & ~((t.run.isin(['E1-ISO', 'E1-REF'])) & (t.reference == 'E1-A3'))]
    return pd.DataFrame({
        'Run': t.run.map(RUNS), 'Compared with': t.reference.map(lambda r: RUNS.get(r, MODELS.get(r, r))),
        'Patients': t.patients, 'C_strat': t.c_strat.map('{:.3f}'.format),
        'Difference (95% CI)': [ci(r.delta, r.ci_low, r.ci_high) for r in t.itertuples()],
        'Gain over B1': t.gain_over_b1.map('{:+.3f}'.format)})


def loto_table(root):
    t = pd.read_csv(root / 'h2' / 'loto' / 'loto.csv')
    r = json.loads((root / 'h2' / 'loto' / 'h2_test.json').read_text())['pooled']
    rows = [{'Held-out trial': TRIALS[x.trial], 'Pipeline chosen': MODELS[x.model], 'Patients': x.patients,
             'pCR': x.pcr, 'Pairs': x.pairs, 'C_strat': f'{x.c_strat:.3f}', 'B1': f'{x.c_strat_b1:.3f}',
             'dC_strat (95% CI)': ci(x.delta, x.ci_low, x.ci_high), 'p (Holm)': f'{x.p:.3f} ({x.p_holm:.3f})'}
            for x in t.itertuples()]
    d = r['delta_c_strat']
    rows.append({'Held-out trial': 'Pooled (untested)', 'Pipeline chosen': 'per trial', 'Patients': r['final']['patients'],
                 'pCR': r['final']['pcr'], 'Pairs': int(t.pairs.sum()), 'C_strat': f"{r['final']['c_strat']:.3f}",
                 'B1': f"{r['b1']['c_strat']:.3f}", 'dC_strat (95% CI)': ci(d['estimate'], d['ci_low'], d['ci_high']),
                 'p (Holm)': ''})
    return pd.DataFrame(rows)


def nact_table(h2):
    d = h2['delta_c_strat']
    return pd.DataFrame([{'Patients': h2['final']['patients'], 'pCR': h2['final']['pcr'], 'Pairs': h2['pairs'],
                          'C_strat, final pipeline (E1)': f"{h2['final']['c_strat']:.3f}",
                          'C_strat, B1': f"{h2['b1']['c_strat']:.3f}",
                          'dC_strat (95% CI), descriptive': ci(d['estimate'], d['ci_low'], d['ci_high']),
                          'AUC, final pipeline': f"{h2['final']['auc']:.3f}", 'AUC, B1': f"{h2['b1']['auc']:.3f}"}])


def segmentation_table(root):
    q = pd.read_csv(root / 'quality' / 'mamamia-auto' / 'quality.csv')

    def med(s):
        return f'{s.median():.2f} ({s.quantile(.25):.2f}-{s.quantile(.75):.2f})'

    return pd.DataFrame([{'Trial': TRIALS[t], 'Patients': len(p), 'Missed (no tumour found)': int(p.missed.sum()),
                          'Dice': med(p.dice), 'Dice, largest component': med(p.dice_main), 'HD95, mm': med(p.hd95_mm),
                          'ASSD, mm': med(p.assd_mm)} for t, p in q.groupby('trial')])


def markdown(frame):
    cells = [[str(c) for c in frame.columns]] + [[str(v) for v in row] for row in frame.itertuples(index=False)]
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '|' + '---|' * len(frame.columns), *lines[1:]])


def main():
    args = base_args(__doc__).parse_args()
    root, out = args.output_dir, args.output_dir / 'paper' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    h2 = json.loads((root / 'h2' / 'external' / 'h2_test.json').read_text())
    tables = {'1_cohort': cohort_table(root, h2), '2_models': models_table(root), '3_ablations': ablations_table(root),
              '4_loto': loto_table(root), '5_nact_pilot': nact_table(h2), '6_segmentation': segmentation_table(root)}
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    (out / 'tables.md').write_text('\n\n'.join(f'## Table {n}\n\n{markdown(t)}' for n, t in tables.items()) + '\n',
                                   encoding='utf-8')
    print(f'wrote {len(tables)} tables to {out}')


if __name__ == '__main__':
    main()
