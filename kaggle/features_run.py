"""Kaggle CPU kernel: builds the feature tables and model inputs from MAMA-MIA's own images and expert masks
(protocol 2 and 5.1) for the study cohort and NACT-Pilot. kaggle/build_features_kernel.py embeds cgmr/, the protocol,
BUILD.json and the case table (keys, trials, MAMA-MIA case IDs; no labels, no clinical values).

Steps: geometry (default setting), crops (B5/B6 inputs), robustness (6 settings x the 200-patient sample), radiomics,
closed / robustness_closed: the same geometry after the 2 mm closing of the topology contingency (protocol 7.2),
s6_remesh07 / s6_remesh15 / s6_smooth30: the closed geometry under S6's mesh settings for every patient (protocol 6), and
auto / auto_closed: geometry from the out-of-fold automatic masks (automatic_masks.zip of kaggle/nnunet_run.py),
quality: automatic vs expert masks (Dice, HD95, ASSD; protocol 7.6), and the trial-leakage sensitivity analyses
(protocol 7.5): iso1mm, the closed geometry from 1 mm voxels, and reference, the kinetic maps' reference statistics.
Each step's folders are zipped into /kaggle/working/<step>.zip, so a download is a few files; summaries and QA tables
also go to /kaggle/working/tables/ and run.json records timings, exit codes and package versions.

Local test: python kaggle/features_run.py --work <empty folder> --mama-mia-root <folder> --cases <csv> --steps geometry
"""
import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path

CODE_ZIP = None  # the builder puts the base64 zip of cgmr/, protocol/, BUILD.json and cases.csv here
CONFIG = None  # and the run settings, e.g. {"steps": ["geometry"], "smoke": true}
PACKAGES = ['pymeshlab==2025.7.post1', 'open3d==0.20.0', 'mirp==2.7.0', 'nibabel==5.4.2']  # requirements-geom.txt
TRIALS = ['ispy2', 'duke', 'ispy1', 'nact']
ROBUSTNESS = ['remesh07', 'remesh15', 'smooth30', 'smooth0', 'erode1', 'dilate1']
SOURCE = 'mamamia-expert'
STEPS = {
    'geometry': ([['cgmr.build_geometry']], [f'geometry/{SOURCE}_default']),
    'crops': ([['cgmr.build_crops']], [f'crops/{SOURCE}']),
    'robustness': ([['cgmr.build_geometry', '--setting', s, '--robustness'] for s in ROBUSTNESS],
                   [f'geometry/{SOURCE}_{s}' for s in ROBUSTNESS]),
    'radiomics': ([['cgmr.build_radiomics']], [f'radiomics/{SOURCE}']),
    # the topology contingency (protocol 7.2): B7 and Method 4 inputs after a 2 mm closing
    'closed': ([['cgmr.build_geometry', '--close-mm', '2']], [f'geometry/{SOURCE}_default_close2']),
    'robustness_closed': ([['cgmr.build_geometry', '--setting', s, '--robustness', '--close-mm', '2'] for s in ROBUSTNESS],
                          [f'geometry/{SOURCE}_{s}_close2' for s in ROBUSTNESS]),
    # S6 (protocol 6): Method 4's closed inputs under three mesh settings, every patient; one step each, so each
    # can run in its own kernel. Same folder names as the robustness sample's: keep the two downloads apart
    **{f's6_{s}': ([['cgmr.build_geometry', '--setting', s, '--close-mm', '2']], [f'geometry/{SOURCE}_{s}_close2'])
       for s in ('remesh07', 'remesh15', 'smooth30')},
    # automatic masks (attach the cgmrnet-v2-automatic-masks kernel): the mask-source factor, H6 and S7
    'auto': ([['cgmr.build_geometry', '--mask-source', 'mamamia-auto']], ['geometry/mamamia-auto_default']),
    'auto_closed': ([['cgmr.build_geometry', '--mask-source', 'mamamia-auto', '--close-mm', '2']],
                    ['geometry/mamamia-auto_default_close2']),
    'quality': ([['cgmr.build_quality', '--mask-source', 'mamamia-auto']], ['quality/mamamia-auto']),  # protocol 7.6
    # the trial-leakage sensitivity analyses (protocol 7.5): the closed geometry built from 1 mm voxels, and the kinetic
    # maps' reference statistics over non-tumour tissue
    'iso1mm': ([['cgmr.build_geometry', '--setting', 'iso1mm', '--close-mm', '2']], [f'geometry/{SOURCE}_iso1mm_close2']),
    'reference': ([['cgmr.build_reference']], [f'reference/{SOURCE}']),
}
AUTO_STEPS = {'auto', 'auto_closed', 'quality'}
SMALL = ('summary.json', 'config.json', 'mesh_qa.csv', 'log.csv', 'quality.csv', 'shape_features.csv',
         'kinetic_reference.csv')


def find_mama_mia():
    hits = sorted(Path('/kaggle/input').glob('**/clinical_and_imaging_info.xlsx'))
    if not hits:
        raise FileNotFoundError('attach the MAMA-MIA dataset: no clinical_and_imaging_info.xlsx under /kaggle/input')
    return hits[0].parent


def versions():
    found = {}
    for package in ('numpy', 'scipy', 'pandas', 'scikit-image', 'nibabel', 'open3d', 'pymeshlab', 'mirp'):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def find_automatic_masks(work):
    hits = sorted(Path('/kaggle/input').glob('**/automatic_masks.zip'))
    if not hits:
        raise FileNotFoundError('attach the cgmrnet-v2-automatic-masks kernel: no automatic_masks.zip under /kaggle/input')
    zipfile.ZipFile(hits[0]).extractall(work / 'auto')  # holds automatic/<case>.nii.gz
    return work / 'auto' / 'automatic'


def smoke_cases(cases):
    """One robustness-sample case per study trial and one other case per trial, NACT-Pilot included."""
    import pandas as pd
    return pd.concat([cases[cases.robustness].groupby('trial').head(1),
                      cases[~cases.robustness].groupby('trial').head(1)]).sort_values('key')


def zip_folders(build, folders, target):
    with zipfile.ZipFile(target, 'w') as z:
        for folder in folders:
            for path in sorted((build / folder).rglob('*')):
                if path.is_file():
                    method = zipfile.ZIP_STORED if path.suffix == '.npz' else zipfile.ZIP_DEFLATED
                    z.write(path, path.relative_to(build).as_posix(), compress_type=method)


def main():
    config = json.loads(CONFIG) if CONFIG else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('/tmp/cgmrnet_features'))
    parser.add_argument('--out', type=Path, default=None, help='default: /kaggle/working on Kaggle, else <work>/out')
    parser.add_argument('--mama-mia-root', type=Path, default=None, help='default: found under /kaggle/input')
    parser.add_argument('--cases', type=Path, default=None, help='default: the embedded case table')
    parser.add_argument('--auto-masks', type=Path, default=None, help='default: unzipped from the attached kernel output')
    parser.add_argument('--steps', nargs='+', default=config.get('steps', ['geometry']), choices=sorted(STEPS))
    parser.add_argument('--smoke', action='store_true', default=config.get('smoke', False))
    parser.add_argument('--workers', type=int, default=config.get('workers', 4))
    args = parser.parse_args()
    on_kaggle = Path('/kaggle/working').exists()
    out = args.out or (Path('/kaggle/working') if on_kaggle else args.work / 'out')
    code, build = args.work / 'code', args.work / 'build'
    for folder in (out / 'logs', code, build):
        folder.mkdir(parents=True, exist_ok=True)
    run = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'steps': {}, 'smoke': args.smoke}
    if on_kaggle:
        pip = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PACKAGES], capture_output=True, text=True)
        (out / 'logs' / 'pip.log').write_text(pip.stdout + pip.stderr)
        if pip.returncode:
            raise SystemExit(f'pip install failed (Internet on and phone-verified account needed): {pip.stderr[-2000:]}')
    if CODE_ZIP:
        zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP))).extractall(code)
    else:  # local test: the working copy
        repo = Path(__file__).resolve().parents[1]
        shutil.copytree(repo / 'cgmr', code / 'cgmr', ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
        shutil.copytree(repo / 'protocol', code / 'protocol', dirs_exist_ok=True)
    import pandas as pd
    cases = pd.read_csv(args.cases or code / 'cases.csv')
    if args.smoke:
        cases = smoke_cases(cases)
    cases.to_csv(args.work / 'cases.csv', index=False)
    root = args.mama_mia_root or find_mama_mia()
    run.update(mama_mia_root=str(root), cases=int(len(cases)), cases_by_trial=cases.trial.value_counts().to_dict(),
               build=json.loads((code / 'BUILD.json').read_text()) if (code / 'BUILD.json').exists() else None,
               python=sys.version.split()[0], versions=versions())
    shared = ['--cases', str(args.work / 'cases.csv'), '--mama-mia-root', str(root), '--output-dir', str(build),
              '--mask-source', SOURCE, '--trials', *TRIALS, '--workers', str(args.workers)]
    if AUTO_STEPS & set(args.steps):
        shared += ['--auto-masks', str(args.auto_masks or find_automatic_masks(args.work))]
    for step in args.steps:
        commands, folders = STEPS[step]
        started, codes = time.time(), []
        with open(out / 'logs' / f'{step}.log', 'a') as log:
            for command in commands:
                print(f'{time.strftime("%H:%M:%S")} {step}: {" ".join(command)}', flush=True)
                log.write(f'\n$ {" ".join(command)}\n')
                log.flush()
                # the step's own options come last, so they override the shared ones (e.g. --mask-source)
                codes.append(subprocess.run([sys.executable, '-m', command[0], *shared, *command[1:]], cwd=code,
                                            stdout=log, stderr=subprocess.STDOUT).returncode)
        zip_folders(build, folders, out / f'{step}.zip')
        for folder in folders:
            for name in SMALL:
                if (build / folder / name).exists():
                    (out / 'tables' / folder).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(build / folder / name, out / 'tables' / folder / name)
        summaries = {f: json.loads((build / f / 'summary.json').read_text()) if (build / f / 'summary.json').exists()
                     else None for f in folders}
        run['steps'][step] = {'exit_codes': codes, 'minutes': round((time.time() - started) / 60, 1),
                              'zip_mb': round((out / f'{step}.zip').stat().st_size / 2 ** 20, 1), 'summaries': summaries}
        (out / 'run.json').write_text(json.dumps(run, indent=2))
        print(f'{step}: exit codes {codes}, {run["steps"][step]["minutes"]} min', flush=True)
    run['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    (out / 'run.json').write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))


if __name__ == '__main__':
    main()
