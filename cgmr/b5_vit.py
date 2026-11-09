"""B5: the published BreastDCEDL pCR model, retrained on our folds (protocol 5.1).

HuggingFace ViT-B/16 at 224 x 224 (the architecture of the published weights: they load strictly), started from
ImageNet-21k weights, scores each of the 3 largest tumour slices as RGB (pre, early, late); the patient score is the
mean slice logit. Image only: the shared loop runs without B1's offset and without the ranking loss.

Run (Kaggle GPU, Internet on for the weights): python -m cgmr.b5_vit --geometry <bundle>/image_crops --tables-root <bundle>
"""
import numpy as np
import torch
import torch.nn as nn

from . import fusion

PRETRAINED = 'google/vit-base-patch16-224-in21k'


class SliceViT(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        from transformers import ViTForImageClassification
        self.vit = (ViTForImageClassification(config) if config is not None
                    else ViTForImageClassification.from_pretrained(PRETRAINED, num_labels=1))

    def forward(self, x, code):
        b, s = x.shape[:2]
        return self.vit(pixel_values=x.flatten(0, 1)).logits.view(b, s).mean(1)


class Slices:
    """uint8 slices scaled as the ViT-in21k processor does, (x / 255 - 0.5) / 0.5; training flips each bag."""

    def __init__(self, x, seed):
        self.x, self.rng = x, np.random.default_rng(seed)

    @staticmethod
    def _scale(x):
        return x.float() / 127.5 - 1

    def batch(self, idx):
        x = self._scale(self.x[idx])
        for dim in (-1, -2):
            flip = torch.as_tensor(self.rng.random(len(idx)) < 0.5, device=x.device).view(-1, 1, 1, 1, 1)
            x = torch.where(flip, x.flip(dim), x)
        return x

    def views(self, idx):
        return [self._scale(self.x[idx])]


class Method:
    """B5: the published BreastDCEDL ViT, retrained on our folds (protocol 5.1)."""
    name = 'B5'
    residual = False
    defaults = {'lr': 3e-5, 'epochs': 30, 'patience': 5, 'amp': True}
    grid = {'lam0': {'lam': 0.0}}

    def __init__(self):
        self.on_device = {}

    def load(self, keys, crops):
        self.x = fusion.load_npz(crops, keys, 'slices')  # uint8 [patients, 3 slices, 3 phases, 224, 224]

    def prepare(self, train, cfg, seed, device):
        if device not in self.on_device:  # move the bundle once, not once per run
            self.on_device = {device: torch.as_tensor(self.x, device=device)}
        return Slices(self.on_device[device], seed)

    def encoder(self, cfg):
        return SliceViT()


if __name__ == '__main__':
    fusion.main(Method())
