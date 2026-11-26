"""B9's embeddings on a Kaggle GPU (protocol 5.1, amendment v1.1): frozen MRI-CORE features from the crops, no labels.

kaggle/build_foundation_kernel.py embeds this script; the crops kernel's output (crops.zip) is attached as a kernel
source. For every patient, each phase of B5's 3 slices is min-max scaled to [0, 1], copied to 3 channels and resized
to 1,024 x 1,024; the output of MRI-CORE's last transformer block (64 x 64 tokens x 768) is averaged over the tokens
and then over the 3 slices, giving 3 x 768 features. Writes embeddings.csv (key + features), log.csv and run.json
(code commit, MRI-CORE commit, the weights' SHA-256, versions) to /kaggle/working.
"""
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO_URL = 'https://github.com/mazurowski-lab/mri_foundation'
REPO_COMMIT = '0f4f452614013873f8bb58a1fd613dbe36b58aba'
WEIGHTS_ID = '1nPkTI3H0vsujlzwY8jxjKwAbOCTJv4yW'  # the README's MRI-CORE checkpoint link (Google Drive)
PHASES = ['pre', 'early', 'late']
SIDE = 1024
BUILD = None  # the builder puts the code commit and settings here


def prepare(slices):
    """uint8 [slices, phases, H, W] -> float [slices * phases, 3, 1024, 1024]: one grey phase per image, min-max per slice."""
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(np.asarray(slices, np.float32)).flatten(0, 1)[:, None]  # [slices * phases, 1, H, W], order s-major
    lo = x.amin(dim=(2, 3), keepdim=True)
    span = x.amax(dim=(2, 3), keepdim=True) - lo
    x = torch.where(span > 0, (x - lo) / span.clamp_min(1e-6), torch.zeros_like(x))
    return F.interpolate(x, size=(SIDE, SIDE), mode='bilinear', align_corners=False).repeat(1, 3, 1, 1)


def features(tokens, n_slices):
    """[slices * phases, 64, 64, 768] block output -> [phases * 768]: token mean, then the mean over slices."""
    pooled = tokens.float().mean(dim=(1, 2)).reshape(n_slices, len(PHASES), -1)
    return pooled.mean(0).flatten().cpu().numpy()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build_model(repo, weights, seed):
    import torch
    torch.manual_seed(seed)
    sys.path.insert(0, str(repo))
    import cfg
    from models.sam import sam_model_registry
    argv, sys.argv = sys.argv, sys.argv[:1]  # cfg.parse_args reads the command line; use its defaults
    try:
        args = cfg.parse_args()
    finally:
        sys.argv = argv
    args.if_encoder_adapter = False  # the README's feature-extraction settings: frozen, no adapters
    args.if_mask_decoder_adapter = False
    model = sam_model_registry['vit_b'](args, checkpoint=str(weights), num_classes=args.num_cls, image_size=SIDE,
                                        pretrained_sam=False)
    return model.image_encoder.eval().cuda()


def block_output(encoder, batch):
    import torch
    out = {}
    handle = encoder.blocks[-1].register_forward_hook(lambda m, i, o: out.update(tokens=o))
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            encoder(batch.cuda())
    finally:
        handle.remove()
    return out['tokens']


def main():
    import torch
    work, tmp = Path('/kaggle/working'), Path('/kaggle/tmp')
    tmp.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'build': BUILD, 'mri_core_commit': REPO_COMMIT}
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown==5.2.0'], check=True)
    repo = tmp / 'mri_foundation'
    subprocess.run(['git', 'clone', '-q', REPO_URL, str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '-q', REPO_COMMIT], check=True)
    weights = tmp / 'MRI_CORE_vitb.pth'
    import importlib
    importlib.invalidate_caches()
    import gdown
    if not gdown.download(id=WEIGHTS_ID, output=str(weights), quiet=False):
        raise RuntimeError('MRI-CORE weights could not be downloaded (protocol 5.1: the MedicalNet fallback applies)')
    record.update(weights_sha256=sha256(weights), weights_bytes=weights.stat().st_size,
                  downloaded=time.strftime('%Y-%m-%dT%H:%M:%S'))
    # the transformer blocks must come from the checkpoint: two builds with different seeds give the same tokens
    probe = prepare(np.random.default_rng(0).integers(0, 255, (1, 3, 224, 224), dtype=np.uint8))[:1]
    a = block_output(build_model(repo, weights, 0), probe).float()
    encoder = build_model(repo, weights, 1)
    b = block_output(encoder, probe).float()
    record['probe_max_abs_gap'] = float((a - b).abs().max())
    if not torch.allclose(a, b, atol=1e-3):
        raise RuntimeError(f"MRI-CORE's blocks depend on the random seed: weights not loaded ({record['probe_max_abs_gap']:.3g})")
    assert tuple(a.shape[1:]) == (64, 64, 768), a.shape
    files = list(Path('/kaggle/input').glob('**/crops/*/*.npz'))  # the crops output, if Kaggle unpacked it
    if not files:
        zips = sorted(Path('/kaggle/input').glob('**/crops.zip'))
        if not zips:
            raise FileNotFoundError('attach the cgmrnet-v2-features-crops kernel: no crops under /kaggle/input')
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(tmp / 'crops')
        files = list((tmp / 'crops').glob('**/*.npz'))
    files = sorted(files, key=lambda p: int(p.stem))
    rows, log = [], []
    for path in files:
        t0 = time.time()
        try:
            with np.load(path) as npz:
                slices = npz['slices']
            batch = prepare(slices)
            tokens = torch.cat([block_output(encoder, batch[i:i + 3]) for i in range(0, len(batch), 3)])
            rows.append([int(path.stem), *features(tokens, slices.shape[0])])
            log.append({'key': int(path.stem), 'error': '', 'seconds': round(time.time() - t0, 2)})
        except Exception as error:  # one bad case must not stop the batch; B9 median-imputes a missing row
            log.append({'key': int(path.stem), 'error': f'{type(error).__name__}: {error}',
                        'seconds': round(time.time() - t0, 2)})
    import pandas as pd
    columns = ['key'] + [f'{phase}_{i:03d}' for phase in PHASES for i in range(768)]
    pd.DataFrame(rows, columns=columns).to_csv(work / 'embeddings.csv', index=False)
    pd.DataFrame(log).to_csv(work / 'log.csv', index=False)
    record.update(patients=len(files), embedded=len(rows), errors=sum(1 for r in log if r['error']),
                  minutes=round((time.time() - started) / 60, 1), gpu=torch.cuda.get_device_name(0),
                  versions={'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version.split()[0]})
    (work / 'run.json').write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k != 'build'}, indent=2))


if __name__ == '__main__':
    main()
