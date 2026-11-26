"""Spatial mask layout shared by inference and the official SFT dataset."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

MASK, NEW_LINE = 5000, 5001

@dataclass
class EditRegion:
    mask: torch.Tensor
    active: torch.Tensor
    bbox: tuple

    @classmethod
    def from_mask(cls, mask, grid_hw, halo=1):
        if halo < 0:
            raise ValueError('halo must be nonnegative')
        mask = torch.as_tensor(mask).bool()
        if mask.ndim != 2:
            raise ValueError('mask must be [H,W]')
        mask = F.adaptive_max_pool2d(mask.float()[None, None], grid_hw)[0, 0].bool()
        coords = mask.nonzero()
        bbox = tuple((coords.amax(0)-coords.amin(0)+1).tolist()) if len(coords) else (0, 0)
        active = F.max_pool2d(mask.float()[None,None], 2*halo+1, stride=1, padding=halo)[0,0].bool()
        return cls(mask, active, bbox)

    @classmethod
    def load(cls, path, grid_hw, halo=1, dataset='binary'):
        from livemgt.masks import decode_mask
        with Image.open(path) as image:
            mask = decode_mask(image, dataset)
        return cls.from_mask(np.array(mask) > 0, grid_hw, halo)

    def target(self, source):
        source = torch.as_tensor(source).long()
        if source.shape != (self.active.numel(), 8):
            raise ValueError('Source must have shape [H*W,8]')
        noisy = source.clone()
        noisy[self.active.flatten().to(source.device)] = MASK
        return noisy

    def suffix_indices(self, sparse=True):
        """Indices in BOA,BOI,[H,W+NEW_LINE],EOI,EOA; no reindexing RoPE."""
        h,w = self.active.shape
        keep = torch.ones(4+h*(w+1), dtype=torch.bool, device=self.active.device)
        if sparse:
            grid = keep[2:-2].reshape(h,w+1)
            grid[:,:w] = self.active
        return keep.nonzero().flatten()

    def scatter(self, source, generated):
        out = source.clone()
        out[self.active.flatten().to(source.device)] = generated.reshape(-1,8)
        return out
