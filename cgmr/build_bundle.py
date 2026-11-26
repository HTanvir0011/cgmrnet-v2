"""Packs the Kaggle input (protocol section 8): tables keyed by integer patient key, the code and protocol (so GPU
runs log the same code and protocol hashes as the laptop) and, optionally, Method 4's surface profiles and the B5/B6
crops. Features built on Kaggle stay there (attach the cgmrnet-v2-features-geometry output instead), so the usual
bundle is tables, code and protocol only. Patient IDs are replaced by 'k<key>' and no NIfTI volume is included.
Upload it only after the licence check.

Run: python -m cgmr.build_bundle --bundle C:/BDCL/kaggle_bundle
     [--geometry <output-dir>/geometry/<source>_default --crops <output-dir>/crops/<source>]
"""
import shutil
import time
from pathlib import Path

from .common import REPO, base_args, code_sha256, protocol_status, save_json
from .data import CHEMO, load_tables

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
    manifest = {'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'patients': len(cohort), 'files': counts,
                'geometry': str(geometry), 'crops': str(crops), 'code_sha256': code_sha256(), **protocol_status()}
    save_json(bundle / 'MANIFEST.json', manifest)
    return manifest


def main():
    parser = base_args(__doc__)
    parser.add_argument('--geometry', type=Path, default=None, help='geometry folder holding surface_profiles/')
    parser.add_argument('--crops', type=Path, default=None, help='folder of <key>.npz crops from cgmr.build_crops')
    parser.add_argument('--bundle', type=Path, required=True, help='new, empty folder to fill')
    args = parser.parse_args()
    manifest = build(args.output_dir, args.geometry, args.crops, args.bundle)
    print(f"bundle of {manifest['patients']} patients: {manifest['files']}; wrote {args.bundle}")


if __name__ == '__main__':
    main()
