"""Synthetic timing check for the GPU models (B5, B6, Method 4). No patient data: random tensors with the real shapes
for a synthetic cohort of 1,450 patients, generated on the machine that runs the check. Each model runs the full
nested CV for 2 epochs per run; timing.json summarises seconds per run from the logs.

kaggle/build_timing_kernel.py embeds the code and builds the Kaggle script kernel. Local test:
    python kaggle/timing_check.py --work <empty folder> --patients 40 --epochs 1 --models B6 M4
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

CODE_ZIP = None  # the builder puts the base64 zip of cgmr/ and protocol/PROTOCOL.md here
MODULES = {'B5': 'cgmr.b5_vit', 'B6': 'cgmr.b6_resnet3d', 'M4': 'cgmr.method4'}
RUN_LINE = re.compile(r'outer \S+ \S+ run \d+: (\d+) epochs, ([\d.]+) s')


def code_zip():
    repo = Path(__file__).resolve().parents[1]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted((repo / 'cgmr').glob('*.py')):
            z.write(p, p.relative_to(repo).as_posix())
        z.write(repo / 'protocol' / 'PROTOCOL.md', 'protocol/PROTOCOL.md')
    return base64.b64encode(buf.getvalue()).decode()


def synthetic(root, n, seed=0):
    """Tables and model inputs with the real shapes; outcomes and images are random."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(root))
    from cgmr.data import CHEMO, assign_folds
    from cgmr.geometry import CHANNELS
    rng = np.random.default_rng(seed)
    trial = rng.choice(['ispy2', 'duke', 'ispy1'], n, p=[982 / 1450, 296 / 1450, 172 / 1450])
    subtype = rng.choice(['hrpos_her2neg', 'her2pos', 'tnbc'], n)
    cohort = pd.DataFrame({'pid': [f'k{i}' for i in range(n)], 'key': np.arange(n), 'trial': trial, 'subtype': subtype,
                           'pcr': (rng.random(n) < 0.3).astype(int), 'age': rng.normal(50, 10, n),
                           'race_white': (rng.random(n) < 0.7).astype(float),
                           'race_black': (rng.random(n) < 0.15).astype(float),
                           'hr': (subtype == 'hrpos_her2neg').astype(float), 'her2': (subtype == 'her2pos').astype(float)})
    for column in CHEMO:
        cohort[column] = np.nan
    (root / 'tables').mkdir(exist_ok=True)
    cohort.to_csv(root / 'tables' / 'cohort.csv', index=False)
    assign_folds(cohort).to_csv(root / 'tables' / 'folds.csv', index=False)
    crops, profiles = root / 'image_crops', root / 'geometry' / 'surface_profiles'
    crops.mkdir(exist_ok=True)
    profiles.mkdir(parents=True, exist_ok=True)
    normal, position = CHANNELS.index('n_z'), CHANNELS.index('p_z')
    for k in range(n):
        np.savez(crops / f'{k}.npz', slices=rng.integers(0, 256, (3, 3, 224, 224), dtype=np.uint8),
                 cube=rng.random((3, 64, 64, 64), dtype=np.float32).astype(np.float16))
        u = rng.normal(size=(2048, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        features = rng.normal(size=(2048, len(CHANNELS))).astype(np.float32)
        features[:, normal:normal + 3], features[:, position:position + 3] = u, 15 * u  # a 15 mm sphere
        np.savez(profiles / f'{k}.npz', features=features.astype(np.float16))


def run_queue(models, device, root, out, epochs, wall):
    for model in models:
        inputs = root / ('geometry' if model == 'M4' else 'image_crops')
        cmd = [sys.executable, '-m', MODULES[model], '--geometry', str(inputs), '--tables-root', str(root),
               '--output-dir', str(out), '--device', device, '--max-epochs', str(epochs)]
        if model == 'M4':
            cmd += ['--configs', 'lam0.5']
        started = time.time()
        with open(out / f'{model}.log', 'w') as log:
            code = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT).returncode
        wall[model] = {'device': device, 'exit_code': code, 'wall_minutes': round((time.time() - started) / 60, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('/tmp/cgmrnet_timing'))
    parser.add_argument('--out', type=Path, default=None, help='default: /kaggle/working on Kaggle, else <work>/out')
    parser.add_argument('--patients', type=int, default=1450)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--models', nargs='+', default=['B5', 'B6', 'M4'], choices=sorted(MODULES))
    args = parser.parse_args()
    import torch
    root, on_kaggle = args.work / 'cgmrnet_v2', Path('/kaggle/working').exists()
    out = args.out or (Path('/kaggle/working') if on_kaggle else args.work / 'out')
    out.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP or code_zip()))).extractall(root)
    started = time.time()
    synthetic(root, args.patients)
    generate_minutes = round((time.time() - started) / 60, 1)
    gpus = torch.cuda.device_count()
    if gpus >= 2:  # B5 alone on one T4; B6 then Method 4 on the other
        queues = [([m for m in args.models if m == 'B5'], 'cuda:0'), ([m for m in args.models if m != 'B5'], 'cuda:1')]
    else:
        queues = [(args.models, 'cuda:0' if gpus else 'cpu')]
    wall = {}
    threads = [threading.Thread(target=run_queue, args=(models, device, root, out, args.epochs, wall))
               for models, device in queues if models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {'patients': args.patients, 'epochs_per_run': args.epochs, 'generate_minutes': generate_minutes,
               'python': sys.version.split()[0], 'torch': torch.__version__,
               'gpus': [torch.cuda.get_device_name(i) for i in range(gpus)], 'models': {}}
    for model, info in wall.items():
        runs = [(int(e), float(s)) for e, s in RUN_LINE.findall((out / f'{model}.log').read_text(errors='replace'))]
        seconds = [s for _, s in runs]
        summary['models'][model] = dict(info, runs=len(runs),
                                        seconds_per_run_mean=round(sum(seconds) / len(seconds), 1) if seconds else None,
                                        seconds_per_run_max=max(seconds) if seconds else None)
    (out / 'timing.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
