"""Copies a Kaggle bundle and adds the input ablations' geometry (S6's mesh settings, S7's automatic masks) under
geometry_inputs/<folder name>/, leaving the bundle's code untouched, so the ablations run the main run's code
(same code hash). Each folder brings surface_profiles/<key>.npz and mesh_qa.csv cut to key and error, which
cgmr.fusion.without_inputs reads to leave out patients whose build failed. No patient ID is copied.

Run: python kaggle/extend_bundle.py --bundle C:/BDCL/kaggle_bundle_v2 --out C:/BDCL/kaggle_bundle_v3 --geometry <folder> [...]
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd


def extend(bundle, out, folders):
    bundle, out = Path(bundle), Path(out)
    if out.exists():
        raise FileExistsError(out)
    shutil.copytree(bundle, out)
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    for folder in map(Path, folders):
        target = out / 'geometry_inputs' / folder.name
        shutil.copytree(folder / 'surface_profiles', target / 'surface_profiles')
        pd.read_csv(folder / 'mesh_qa.csv')[['key', 'error']].to_csv(target / 'mesh_qa.csv', index=False)
        files = sorted((target / 'surface_profiles').iterdir())
        assert files and all(f.suffix == '.npz' and f.stem.isdigit() for f in files), f'{folder}: not <key>.npz files'
        manifest['files'][f'geometry_inputs/{folder.name}/surface_profiles'] = len(files)
    manifest.update(extended=time.strftime('%Y-%m-%dT%H:%M:%S'), extended_from=str(bundle),
                    geometry_inputs=[str(f) for f in folders])
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new folder')
    parser.add_argument('--geometry', type=Path, nargs='+', required=True, help='geometry folders from cgmr.build_geometry')
    args = parser.parse_args()
    print(json.dumps(extend(args.bundle, args.out, args.geometry)['files'], indent=2))


if __name__ == '__main__':
    main()
