"""Pre-declared mask and mesh QA (protocol section 7.3) for one geometry folder, read against the study cohort.

Run: python -m cgmr.qa --geometry <output-dir>/geometry/<source>_default
Writes <geometry>/qa_check.json and qa_by_trial.csv:
- spacing sanity: NIfTI header in-plane spacing within 2% of BreastDCEDL `xy_spacing` in >= 95% of patients, or stop;
  slice spacing vs `slice_thick` and mask volume vs `tum_vol` (other annotations, mL) are reported per trial;
- the topology contingency: if more than half of the masks are not genus 0, B7 and Method 4 use the 2 mm closing;
- errors, failed QA, meshes repaired twice or excluded from shape analyses, masks touching the volume or window
  border, and possible multifocal cases.
"""
from pathlib import Path

import pandas as pd

from .common import base_args, save_json
from .data import load_tables

SPACING_TOLERANCE, SPACING_SHARE, CONTINGENCY_SHARE = 0.02, 0.95, 0.5


def check(qa, cohort):
    """(summary dict, per-trial table) for the study patients; patients missing from qa count as not processed."""
    qa = qa.assign(**{c: v for c, v in (('repair_rounds', 1), ('excluded_shape', False)) if c not in qa})  # older runs
    study = cohort[['key', 'trial', 'spacing_z', 'spacing_xy', 'tum_vol_meta']].merge(
        qa.drop(columns=['trial', 'tum_vol_meta'], errors='ignore'), on='key', how='left')
    processed = study.seconds.notna()
    failed = processed & study.error.astype('string').fillna('').ne('')
    ok = processed & ~failed
    inplane = ((study.spacing_row / study.spacing_xy - 1).abs() <= SPACING_TOLERANCE) & \
              ((study.spacing_col / study.spacing_xy - 1).abs() <= SPACING_TOLERANCE)
    study = study.assign(processed=processed, failed=failed, ok=ok, inplane_ok=inplane & ok,
                         slice_ratio=study.spacing_slice / study.spacing_z, volume_ratio=study.vol_mask_ml / study.tum_vol_meta)

    def summarise(part):
        good = part[part.ok]
        return pd.Series({
            'patients': len(part), 'processed': int(part.processed.sum()), 'errors': int(part.failed.sum()),
            'pass_qa': int(good.pass_qa.astype(bool).sum()), 'not_genus0': int(good.flag_topology.astype(bool).sum()),
            'repaired_twice': int((good.repair_rounds == 2).sum()), 'excluded_shape': int(good.excluded_shape.astype(bool).sum()),
            'multifocal': int(good.flag_multifocal.astype(bool).sum()),
            'touches_border': int(good.touches_crop_border.astype(bool).sum()),
            'inplane_within_2pct': good.inplane_ok.mean(), 'slice_ratio_median': good.slice_ratio.median(),
            'volume_ratio_median': good.volume_ratio.median()})

    by_trial = study.groupby('trial').apply(summarise, include_groups=False)
    total = summarise(study)
    good = study[study.ok]
    summary = {**total.to_dict(),
               'spacing_rule_pass': bool(total.inplane_within_2pct >= SPACING_SHARE),
               'not_genus0_share': float(good.flag_topology.astype(bool).mean()) if len(good) else None,
               'contingency_applies': bool(good.flag_topology.astype(bool).mean() > CONTINGENCY_SHARE) if len(good) else None,
               'spacing_outliers': study.loc[study.ok & ~study.inplane_ok, 'key'].astype(int).tolist(),
               'error_keys': study.loc[study.failed, 'key'].astype(int).tolist(),
               'excluded_shape_keys': study.loc[study.ok & study.excluded_shape.astype(bool), 'key'].astype(int).tolist(),
               'not_processed_keys': study.loc[~study.processed, 'key'].astype(int).tolist()}
    return summary, by_trial


def main():
    parser = base_args(__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help='geometry folder holding mesh_qa.csv')
    args = parser.parse_args()
    cohort, _ = load_tables(args.output_dir)
    summary, by_trial = check(pd.read_csv(args.geometry / 'mesh_qa.csv'), cohort)
    by_trial.to_csv(args.geometry / 'qa_by_trial.csv')
    save_json(args.geometry / 'qa_check.json', summary)
    print(by_trial.round(3).to_string())
    for key in ('spacing_rule_pass', 'not_genus0_share', 'contingency_applies'):
        print(f'{key}: {summary[key]}')
    for key in ('spacing_outliers', 'error_keys', 'excluded_shape_keys', 'not_processed_keys'):
        print(f'{key}: {len(summary[key])} {summary[key][:20]}')


if __name__ == '__main__':
    main()
