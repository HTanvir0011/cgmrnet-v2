"""Kaggle GPU kernel for the label-trained models: the jobs kaggle/build_gpu_kernel.py embeds, spread over the GPUs
(job i on GPU i mod n), each GPU running its jobs one after another (a crashed job does not stop the next). B5 and B6 read the crops kernel's output
(crops.zip); Method 4 reads the closed surface profiles inside the bundle, and its main run's outer splits run in two
parts (--outers), merged at the end. Both reads those profiles and Method 2's habitat inputs from geometry_inputs/.
An input geometry missing from the bundle (S6's mesh settings) comes from an attached feature kernel's output.

Inputs: the private bundle from cgmr.build_bundle (dataset <user>/cgmrnet-v2-tensors, uploaded as bundle.zip after the
licence check) and, for B5 and B6, the crops kernel's output. The bundle's own cgmr/ code runs, so every run logs the
bundle's code and protocol hashes. Writes runs/<model>/<analysis>, the logs and run.json to /kaggle/working, and the runs
again as runs.zip. Logs show epochs and timings only: outer-fold predictions stay sealed until gate 3.
"""
import json
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

JOBS = None  # the builder puts the jobs here: [[module, log, input ('crops' or 'geometry'), [extra arguments]], ...]
BUILD = None  # and the code commit
MERGE = 'import sys; from cgmr.fusion import merge_parts; merge_parts(sys.argv[1])'


def unpacked(root, archive, marker, tmp):
    """The folder holding `marker` under root, after extracting `archive` into tmp if the input kept it zipped."""
    hits = sorted(Path(root).glob(f'**/{marker}'))
    if not hits:
        zips = sorted(Path(root).glob(f'**/{archive}'))
        if not zips:
            raise FileNotFoundError(f'no {marker} and no {archive} under {root}: attach the input')
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(tmp)
        hits = sorted(Path(tmp).glob(f'**/{marker}'))
    return hits[0].parent


def attached_geometry(name, tmp, root='/kaggle/input'):
    """A geometry folder from an attached feature kernel's output (its step zip holds geometry/<name>/), with only what
    Method 4 reads: surface_profiles/ and mesh_qa.csv."""
    # found by surface_profiles/, not mesh_qa.csv: the output keeps a copy of mesh_qa.csv in tables/geometry/<name>/
    hits = sorted(Path(root).glob(f'**/geometry/{name}/surface_profiles'))
    if hits:  # Kaggle unpacked the zip
        return hits[0].parent
    for archive in sorted(Path(root).glob('**/*.zip')):
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.namelist()
                       if m.startswith(f'geometry/{name}/surface_profiles/') or m == f'geometry/{name}/mesh_qa.csv']
            if members:
                z.extractall(tmp, members)
                return Path(tmp) / 'geometry' / name
    raise FileNotFoundError(f'{name}: not in the bundle and in no attached kernel output')


def main():
    import torch
    work, tmp, started = Path('/kaggle/working'), Path('/kaggle/tmp'), time.time()
    bundle = unpacked('/kaggle/input', 'bundle.zip', 'MANIFEST.json', tmp / 'bundle')
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    inputs = {}
    if any(job[2] == 'crops' for job in JOBS):
        inputs['crops'] = unpacked('/kaggle/input', 'crops.zip', 'crops/*/*.npz', tmp / 'features')
    for source in {job[2] for job in JOBS} - {'crops'}:  # 'geometry', or geometry_inputs/<folder> for S6 and S7
        inputs[source] = (bundle / source if (bundle / source).exists()
                          else attached_geometry(Path(source).name, tmp / 'attached'))
    found = {name: len(list((path if name == 'crops' else path / 'surface_profiles').glob('*.npz')))
             for name, path in inputs.items()}
    if not manifest['frozen'] or min(found.values()) < manifest['patients']:
        raise RuntimeError(f'the bundle is not frozen or inputs are missing: {found}, {manifest}')
    gpus = torch.cuda.device_count()
    record = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'build': BUILD, 'manifest': manifest, 'jobs': JOBS,
              'gpus': [torch.cuda.get_device_name(i) for i in range(gpus)]}

    def launch(job, device):
        module, log, source, extra = job
        return subprocess.Popen([sys.executable, '-m', module, '--geometry', str(inputs[source]), '--tables-root',
                                 str(bundle), '--device', device, *extra], cwd=bundle, stdout=open(work / log, 'w'),
                                stderr=subprocess.STDOUT)

    n = max(gpus, 1)

    def lane(i):  # GPU i runs jobs i, i + n, i + 2n, ... one after another
        return [(job[1], launch(job, f'cuda:{i}').wait()) for job in JOBS[i::n]]

    with ThreadPoolExecutor(n) as pool:
        exits = dict(pair for done in pool.map(lane, range(n)) for pair in done)
    codes = [exits[job[1]] for job in JOBS]
    record.update(exit={job[1]: exits[job[1]] for job in JOBS}, minutes=round((time.time() - started) / 60, 1))
    if not any(codes):  # join the --outers parts of each run
        for run_dir in sorted({p.parent for p in (work / 'runs').glob('*/*/part-*')}):
            with open(work / 'merge.log', 'a') as log:
                code = subprocess.run([sys.executable, '-c', MERGE, str(run_dir)], cwd=bundle, stdout=log,
                                      stderr=subprocess.STDOUT).returncode
            record.setdefault('merged', {})[str(run_dir.relative_to(work))] = code
    (work / 'run.json').write_text(json.dumps(record, indent=2))
    if (work / 'runs').exists():
        shutil.make_archive(str(work / 'runs'), 'zip', work, 'runs')
    print(json.dumps({k: v for k, v in record.items() if k != 'manifest'}, indent=2))
    if any(codes) or any(record.get('merged', {}).values()):
        raise SystemExit(f"a job or merge failed: {record['exit']}, {record.get('merged')}")


if __name__ == '__main__':
    main()
