"""Copies a Kaggle bundle and adds the input ablations' geometry (S6's mesh settings, S7's automatic masks) under
geometry_inputs/<folder name>/, leaving the bundle's code untouched, so the ablations run the main run's code
(same code hash). Each folder brings surface_profiles/<key>.npz and mesh_qa.csv cut to key and error, which
cgmr.fusion.without_inputs reads to leave out patients whose build failed. --habitats adds a folder's
habitat_inputs/<key>.npz the same way, for Both's Method 2 half, and --reference the kinetic reference statistics for
REF (protocol 7.5) as reference/kinetic_reference.csv. No patient ID is copied.

Run: python kaggle/extend_bundle.py --bundle C:/BDCL/kaggle_bundle_v2 --out C:/BDCL/kaggle_bundle_v3 --geometry <folder> [...]
     python kaggle/extend_bundle.py --bundle <bundle> --out <new folder> --habitats C:/BDCL/outputs/geometry/mamamia-expert_default
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd


def copy_keyed(source, target):
    """Copies a folder of <key>.npz files and returns how many there are."""
    shutil.copytree(source, target)
    files = sorted(Path(target).iterdir())
    assert files and all(f.suffix == '.npz' and f.stem.isdigit() for f in files), f'{source}: not <key>.npz files'
    return len(files)


def extend(bundle, out, folders, habitats=(), reference=None):
    bundle, out = Path(bundle), Path(out)
    if out.exists():
        raise FileExistsError(out)
    shutil.copytree(bundle, out)
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    if reference:  # REF's kinetic reference statistics, keyed by key: the patient ID is dropped
        (out / 'reference').mkdir()
        pd.read_csv(reference).drop(columns=['pid']).to_csv(out / 'reference' / 'kinetic_reference.csv', index=False)
        manifest['files']['reference/kinetic_reference.csv'] = 1
    for folder in map(Path, folders):
        target = out / 'geometry_inputs' / folder.name
        manifest['files'][f'geometry_inputs/{folder.name}/surface_profiles'] = copy_keyed(folder / 'surface_profiles',
                                                                                          target / 'surface_profiles')
        pd.read_csv(folder / 'mesh_qa.csv')[['key', 'error']].to_csv(target / 'mesh_qa.csv', index=False)
    for folder in map(Path, habitats):
        manifest['files'][f'geometry_inputs/{folder.name}/habitat_inputs'] = copy_keyed(
            folder / 'habitat_inputs', out / 'geometry_inputs' / folder.name / 'habitat_inputs')
    manifest.update(extended=time.strftime('%Y-%m-%dT%H:%M:%S'), extended_from=str(bundle),
                    geometry_inputs=[str(f) for f in folders], habitat_inputs=[str(f) for f in habitats],
                    kinetic_reference=str(reference) if reference else None)
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new folder')
    parser.add_argument('--geometry', type=Path, nargs='*', default=[], help='geometry folders from cgmr.build_geometry')
    parser.add_argument('--habitats', type=Path, nargs='*', default=[], help='geometry folders whose habitat_inputs/ to add')
    parser.add_argument('--reference', type=Path, default=None, help="cgmr.build_reference's kinetic_reference.csv (REF)")
    args = parser.parse_args()
    if not args.geometry and not args.habitats and not args.reference:
        parser.error('nothing to add: give --geometry, --habitats and/or --reference')
    print(json.dumps(extend(args.bundle, args.out, args.geometry, args.habitats, args.reference)['files'], indent=2))


if __name__ == '__main__':
    main()
