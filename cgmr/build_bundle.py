"""Packs the Kaggle input (protocol section 8): tables keyed by integer patient key, the code and protocol (so GPU
runs log the same code and protocol hashes as the laptop) and, optionally, Method 4's surface profiles and the B5/B6
crops. Features built on Kaggle stay there (attach the cgmrnet-v2-features-geometry output instead), so the usual
bundle is tables, code and protocol only. Patient IDs are replaced by 'k<key>' and no NIfTI volume is included.
Upload it only after the licence check.

Run: python -m cgmr.build_bundle --bundle C:/BDCL/kaggle_bundle
     [--geometry <output-dir>/geometry/<source>_default --crops <output-dir>/crops/<source>]
Back on the laptop, put the real IDs into runs made on Kaggle, so every run pairs with the others by pid:
     python -m cgmr.build_bundle --restore <output-dir>/runs/B5/primary [...]
"""
import shutil
import time
from pathlib import Path

import pandas as pd

from .common import REPO, base_args, code_sha256, protocol_status, save_json
from .data import CHEMO, EXTERNAL, load_tables

COLUMNS = ['key', 'trial', 'subtype', 'pcr', 'age', 'race_white', 'race_black', 'hr', 'her2', *CHEMO]


def build(tables_root, geometry, crops, bundle):
    """geometry and crops may be None: their files are then left out."""
    bundle = Path(bundle)
    if bundle.exists() and any(bundle.iterdir()):
        raise FileExistsError(f'{bundle} is not empty')
    cohort, folds = load_tables(Path(tables_root))
    pseudo = 'k' + cohort.key.astype(str)
    (bundle / 'tables').mkdir(parents=True)
    cohort[COLUMNS].assign(pid=pseudo)[['pid'] + COLUMNS].to_csv(bundle / 'tables' / 'cohort.csv', index=False)
    folds.assign(pid=pseudo).to_csv(bundle / 'tables' / 'folds.csv', index=False)
    external = Path(tables_root) / 'tables' / EXTERNAL
    n_external = 0
    if external.exists():  # NACT-Pilot's inputs for the external analysis: keyed, without labels or case IDs
        nact = pd.read_csv(external)[[c for c in COLUMNS if c != 'pcr']]
        nact.assign(pid='k' + nact.key.astype(str))[['pid'] + list(nact.columns)].to_csv(bundle / 'tables' / EXTERNAL,
                                                                                          index=False)
        n_external = len(nact)
    counts = {}
    for source, target in [(geometry and Path(geometry) / 'surface_profiles', 'geometry/surface_profiles'),
                           (crops and Path(crops), 'image_crops')]:
        if source is None:
            continue
        (bundle / target).mkdir(parents=True)
        files = sorted(source.glob('*.npz'))
        for f in files:
            shutil.copy2(f, bundle / target / f.name)
        counts[target] = len(files)
    shutil.copytree(REPO / 'cgmr', bundle / 'cgmr', ignore=shutil.ignore_patterns('__pycache__'))
    (bundle / 'protocol').mkdir()
    for name in ('PROTOCOL.md', 'PROTOCOL.sha256'):
        if (REPO / 'protocol' / name).exists():
            shutil.copy2(REPO / 'protocol' / name, bundle / 'protocol' / name)
    manifest = {'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'patients': len(cohort),
                'external_patients': n_external, 'files': counts,
                'geometry': str(geometry), 'crops': str(crops), 'code_sha256': code_sha256(), **protocol_status()}
    save_json(bundle / 'MANIFEST.json', manifest)
    return manifest


def restore(run_dir, tables_root):
    """Replaces the bundle's pseudonym k<key> by the real pid in a run's prediction files, in place."""
    root = Path(tables_root)
    pids = load_tables(root, external=(root / 'tables' / EXTERNAL).exists())[0].set_index('key').pid
    for path in sorted(Path(run_dir).glob('*predictions.csv')):
        frame = pd.read_csv(path)
        real = frame.key.map(pids)
        if not (frame.pid == 'k' + frame.key.astype(str)).all() or real.isna().any():
            raise ValueError(f'{path}: pid is not the bundle pseudonym k<key> of a cohort patient')
        frame.assign(pid=real).to_csv(path, index=False)


def main():
    parser = base_args(__doc__)
    parser.add_argument('--geometry', type=Path, default=None, help='geometry folder holding surface_profiles/')
    parser.add_argument('--crops', type=Path, default=None, help='folder of <key>.npz crops from cgmr.build_crops')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--bundle', type=Path, help='new, empty folder to fill')
    target.add_argument('--restore', type=Path, nargs='+', help='run folders made on Kaggle from the bundle')
    args = parser.parse_args()
    if args.restore:
        for run_dir in args.restore:
            restore(run_dir, args.output_dir)
            print(f'real patient IDs restored in {run_dir}')
        return
    manifest = build(args.output_dir, args.geometry, args.crops, args.bundle)
    print(f"bundle of {manifest['patients']} patients: {manifest['files']}; wrote {args.bundle}")


if __name__ == '__main__':
    main()
