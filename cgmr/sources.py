"""Which patients the builders process and where they read each one's three phases, tumour mask and voxel spacing.

- mamamia-expert: MAMA-MIA's own images with its expert masks, the study source from 2026-11-26 (protocol 2).
- mamamia-auto: the same images and window with automatic masks (out-of-fold nnU-Net, kaggle/nnunet_run.py).
- breastdcedl: BreastDCEDL MinCrop arrays and masks (I-SPY only), kept for code tests.

Patients come from the study cohort (cgmr.data.load_tables) or, on Kaggle, from a case table (key, pid, trial,
mama_mia_id, robustness) that holds no labels and no clinical values.
"""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import mamamia, mincrop
from .data import load_tables, robustness_sample

MASK_SOURCES = ['mamamia-expert', 'mamamia-auto', 'breastdcedl']
NACT_KEY = 10000  # NACT-Pilot (external) keys are 10000 + case number, apart from the study keys 0-1449


def add_args(parser):
    parser.add_argument('--trials', nargs='+', default=['ispy2', 'duke', 'ispy1'])
    parser.add_argument('--mask-source', default='mamamia-expert', choices=MASK_SOURCES)
    parser.add_argument('--cases', type=Path, default=None, help='case table to use instead of the study cohort (Kaggle)')
    parser.add_argument('--mama-mia-root', type=Path, default=None,
                        help='mamamia-expert: folder holding images/ and segmentations/ (default: <data-root>/mama_mia)')
    parser.add_argument('--auto-masks', type=Path, default=None,
                        help='mamamia-auto: folder of <case>.nii.gz automatic masks (default: <mama-mia-root>/automatic)')
    parser.add_argument('--extracted', type=Path, default=None, help='breastdcedl: the extracted MinCrop archives')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)


def study_cases(root):
    """The study cohort with its robustness-sample flag (protocol 7.4), drawn from all three trials."""
    cohort, _ = load_tables(Path(root))
    return cohort.assign(robustness=cohort.pid.isin(robustness_sample(cohort)))


def kaggle_cases(root, clinical):
    """The case table for Kaggle: the study cohort and NACT-Pilot, with MAMA-MIA case IDs as pid."""
    study = study_cases(root)
    nact = sorted(clinical.patient_id[clinical.dataset == 'NACT'])
    table = pd.concat([study[['key', 'trial', 'mama_mia_id', 'robustness']],
                       pd.DataFrame({'key': [NACT_KEY + int(c.split('_')[1]) for c in nact], 'trial': 'nact',
                                     'mama_mia_id': nact, 'robustness': False})], ignore_index=True)
    assert table.key.is_unique
    return table.assign(pid=table.mama_mia_id)[['key', 'pid', 'trial', 'mama_mia_id', 'robustness']]


def jobs(args, robustness=False, skip_missing=False):
    """(row, source) pairs for the builders' workers; rows become namespaces so they pickle."""
    table = pd.read_csv(args.cases) if args.cases else study_cases(args.output_dir)
    table = table[table.trial.isin(args.trials)]
    if robustness:
        table = table[table.robustness]
    table = table[table.breastdcedl_mask] if args.mask_source == 'breastdcedl' else table[table.mama_mia_id.notna()]
    table = table.head(args.limit) if args.limit else table
    rows = [SimpleNamespace(**r) for r in table.to_dict('records')]
    if args.mask_source.startswith('mamamia'):
        root = args.mama_mia_root or args.data_root / 'mama_mia'
        masks = (args.auto_masks or root / 'automatic') if args.mask_source == 'mamamia-auto' else None
        return [(r, ('mamamia', root, masks)) for r in rows]
    index = mincrop.build_index(args.extracted or args.data_root / 'extracted', table)
    pairs = [(r, ('mincrop', *mincrop.paths_for(index, r))) for r in rows]
    if skip_missing:
        pairs = [(r, s) for r, s in pairs if s[2] is not None and None not in s[1]]
    return pairs


def load(row, source):
    """(pre, early, late), the raw tumour mask and the spacing (slice axis first) in mm for one patient."""
    kind, *where = source
    if kind == 'mamamia':
        return mamamia.load_case(where[0], row.mama_mia_id, *where[1:])
    phase_paths, mask_file = where
    if mask_file is None or None in phase_paths:
        raise FileNotFoundError('mask or phase file missing from the extracted archives')
    images, mask = mincrop.phases(phase_paths), mincrop.binary_mask(mask_file)
    if images[0].shape != mask.shape:
        raise ValueError(f'mask shape {mask.shape} differs from phase shape {images[0].shape}')
    return tuple(images), mask, mincrop.spacing(row)
