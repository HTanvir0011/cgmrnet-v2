"""B3 inputs: IBSI-compliant radiomics (MIRP) of the three phases and three kinetic maps, in the tumour and in a
0-5 mm tissue shell, after trilinear resampling to 1 mm isotropic voxels (protocol 5.1).

Run: python -m cgmr.build_radiomics --trials ispy1 --mask-source breastdcedl
Writes <output-dir>/radiomics/<source>/{features.csv, log.csv, summary.json}: one row per patient, columns
<image>_<roi>__<MIRP feature>. Morphology is computed once, from the early phase in the tumour.
"""
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import ndimage

from . import geometry as g
from . import mincrop
from .build_geometry import MASK_SOURCES
from .common import base_args, lock_run, save_json

SHELL_MM = 5.0
FAMILIES = ['statistics', 'intensity_histogram', 'glcm', 'glrlm', 'glszm', 'gldzm', 'ngtdm', 'ngldm']
FEATURE_PREFIXES = ('stat_', 'ih_', 'cm_', 'rlm_', 'szm_', 'dzm_', 'ngt_', 'ngl_', 'morph_')
# phases are in arbitrary MR units, hence a fixed bin number; kinetic maps share fixed units across trials,
# hence fixed bin widths starting at the lower end of their clipping range
DISCRETISATION = {'pre': ('fixed_bin_number', 32), 'early': ('fixed_bin_number', 32), 'late': ('fixed_bin_number', 32),
                  'washin': ('fixed_bin_size', 0.1), 'washout': ('fixed_bin_size', 0.05), 'ser': ('fixed_bin_size', 0.1)}


def to_1mm(volume, spacing, crop):
    return ndimage.zoom(volume[crop].astype(np.float32), np.asarray(spacing, float), order=1)


def mirp_features(name, image, mask, families):
    from mirp import extract_features
    method, value = DISCRETISATION[name]
    settings = ({'base_discretisation_n_bins': value} if method == 'fixed_bin_number' else
                {'base_discretisation_bin_width': value, 'resegmentation_intensity_range': list(g.KINETIC_RANGE[name])})
    table = extract_features(image=image, mask=mask.astype(np.uint8), image_modality='mr', base_feature_families=families,
                             base_discretisation_method=method, export_features=True, write_features=False, **settings)[0]
    return {c: table[c].iloc[0] for c in table.columns if c.startswith(FEATURE_PREFIXES)}


def process(job):
    row, phase_paths, mask_file = job
    logging.disable(logging.WARNING)  # MIRP logs every image; failures still reach log.csv
    warnings.filterwarnings('ignore')
    started = time.time()
    record, features = {'pid': row.pid, 'key': int(row.key), 'error': ''}, {}
    try:
        if mask_file is None or None in phase_paths:
            raise FileNotFoundError('mask or phase file missing from the extracted archives')
        spacing = mincrop.spacing(row)
        tumour, _ = g.outer_margin_mask(mincrop.binary_mask(mask_file))
        pre, early, late = mincrop.phases(phase_paths)
        maps, tissue = g.kinetic_maps(pre, early, late)
        shell = (ndimage.distance_transform_edt(~tumour, sampling=spacing) <= SHELL_MM) & ~tumour & tissue
        margin = np.ceil(SHELL_MM / np.asarray(spacing)).astype(int) + 2
        idx = np.argwhere(tumour)
        crop = tuple(slice(max(lo - m, 0), hi + m + 1) for lo, hi, m in zip(idx.min(0), idx.max(0), margin))
        rois = {'tumour': to_1mm(tumour, spacing, crop) >= 0.5, 'shell': to_1mm(shell, spacing, crop) >= 0.5}
        for name, volume in {'pre': pre, 'early': early, 'late': late, **maps}.items():
            image = to_1mm(volume, spacing, crop)
            for roi, mask in rois.items():
                families = FAMILIES + (['morphology'] if (name, roi) == ('early', 'tumour') else [])
                features.update({f'{name}_{roi}__{k}': v for k, v in mirp_features(name, image, mask, families).items()})
    except Exception as error:  # one bad case must not stop the batch; it is logged in log.csv
        record['error'] = f'{type(error).__name__}: {error}'
        features = {}
    record.update(seconds=round(time.time() - started, 1), features=len(features))
    return record, {'pid': row.pid, 'key': int(row.key), **features} if features else None


def main():
    parser = base_args(__doc__)
    parser.add_argument('--trials', nargs='+', default=['ispy2', 'duke', 'ispy1'])
    parser.add_argument('--mask-source', default='breastdcedl', choices=MASK_SOURCES)
    parser.add_argument('--extracted', type=Path, default=None)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    cohort = pd.read_csv(args.output_dir / 'tables' / 'cohort.csv')
    rows = cohort[cohort.trial.isin(args.trials)]
    if args.mask_source == 'breastdcedl':
        rows = rows[rows.breastdcedl_mask]
    rows = rows.head(args.limit) if args.limit else rows
    out = args.output_dir / 'radiomics' / args.mask_source
    lock_run(out, {'step': 'build_radiomics', 'trials': args.trials, 'mask_source': args.mask_source,
                   'patients': len(rows), 'shell_mm': SHELL_MM, 'families': FAMILIES, 'discretisation': DISCRETISATION,
                   'resampling': '1 mm isotropic, trilinear; masks thresholded at 0.5'})
    index = mincrop.build_index(args.extracted or args.data_root / 'extracted', cohort)
    jobs = [(row, *mincrop.paths_for(index, row)) for row in (SimpleNamespace(**r) for r in rows.to_dict('records'))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process, jobs))
    log = pd.DataFrame([r for r, _ in results])
    log.to_csv(out / 'log.csv', index=False)
    pd.DataFrame([f for _, f in results if f]).to_csv(out / 'features.csv', index=False)
    summary = {'patients': len(log), 'errors': int((log.error != '').sum()), 'features': int(log.features.max()),
               'seconds_per_patient_median': float(log.seconds.median())}
    save_json(out / 'summary.json', summary)
    print(summary)
    if summary['errors']:
        print(log.loc[log.error != '', ['pid', 'error']].to_string())


if __name__ == '__main__':
    main()
