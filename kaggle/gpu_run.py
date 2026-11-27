"""Kaggle GPU kernel for the label-trained image baselines (protocol 5.1): B5 on cuda:0 and B6 on cuda:1, or one after
the other on a single GPU.

Inputs: the private bundle from cgmr.build_bundle (dataset <user>/cgmrnet-v2-tensors, uploaded as bundle.zip after the
licence check) and the crops kernel's output (crops.zip). The bundle's own cgmr/ code runs, so every run logs the
bundle's code and protocol hashes. Writes runs/<model>/primary, the logs and run.json to /kaggle/working, and the runs
again as runs.zip. Logs show epochs and timings only: outer-fold predictions stay sealed until gate 3.
"""
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

JOBS = [('cgmr.b5_vit', 'b5.log'), ('cgmr.b6_resnet3d', 'b6.log')]
BUILD = None  # the builder puts the code commit here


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


def main():
    import torch
    work, tmp, started = Path('/kaggle/working'), Path('/kaggle/tmp'), time.time()
    bundle = unpacked('/kaggle/input', 'bundle.zip', 'MANIFEST.json', tmp / 'bundle')
    crops = unpacked('/kaggle/input', 'crops.zip', 'crops/*/*.npz', tmp / 'features')
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    if not manifest['frozen'] or len(list(crops.glob('*.npz'))) < manifest['patients']:
        raise RuntimeError(f'the bundle is not frozen or crops are missing: {manifest}')
    gpus = torch.cuda.device_count()
    record = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'build': BUILD, 'manifest': manifest,
              'gpus': [torch.cuda.get_device_name(i) for i in range(gpus)]}

    def launch(module, log, device):
        return subprocess.Popen([sys.executable, '-m', module, '--geometry', str(crops), '--tables-root', str(bundle),
                                 '--device', device], cwd=bundle, stdout=open(work / log, 'w'), stderr=subprocess.STDOUT)

    if gpus > 1:
        codes = [p.wait() for p in [launch(m, log, f'cuda:{i}') for i, (m, log) in enumerate(JOBS)]]
    else:
        codes = [launch(m, log, 'cuda:0').wait() for m, log in JOBS]
    record.update(exit=dict(zip([m for m, _ in JOBS], codes)), minutes=round((time.time() - started) / 60, 1))
    (work / 'run.json').write_text(json.dumps(record, indent=2))
    if (work / 'runs').exists():
        shutil.make_archive(str(work / 'runs'), 'zip', work, 'runs')
    print(json.dumps({k: v for k, v in record.items() if k != 'manifest'}, indent=2))
    if any(codes):
        raise SystemExit(f"a job failed: {record['exit']}")


if __name__ == '__main__':
    main()
