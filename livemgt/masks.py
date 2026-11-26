"""Dataset-specific white=edit masks and shared image geometry.

Mask semantics follow EditMGT src/mask_utils.py (MagicBrush alpha cutouts).
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def decode_mask(image, dataset='binary'):
    dataset = dataset.lower().replace('-', '').replace('_','')
    if dataset not in ('binary','magicbrush','interedit','maskedit'):
        raise ValueError('unknown mask dataset')
    image = ImageOps.exif_transpose(image)
    if dataset == 'magicbrush' and ('A' in image.getbands() or (image.mode == 'P' and 'transparency' in image.info)):
        image = ImageOps.invert(image.convert('RGBA').getchannel('A'))
    elif dataset == 'binary' and 'A' in image.getbands():
        raise ValueError('RGBA masks require explicit dataset semantics or a normalized binary mask')
    image = image.convert('L')
    threshold = 1 if image.getextrema()[1] <= 1 else 128
    return image.point(lambda value: 255 if value >= threshold else 0)


def resize_mask(mask, size):
    width, height = size
    pixels = torch.from_numpy(np.array(mask, copy=True)).float()[None, None]
    reduced = (min(height, mask.height), min(width, mask.width))
    pixels = F.adaptive_max_pool2d(pixels, reduced)
    image = Image.fromarray(pixels[0,0].byte().numpy())
    return image.resize(size, Image.Resampling.NEAREST)


def align_triplet(source, target, mask, resolution=512, crop='center'):
    source, target = [ImageOps.exif_transpose(im).convert('RGB') for im in (source, target)]
    if mask.size not in (source.size, target.size):
        raise ValueError('Mask geometry must match Source or registered Target')
    if resolution < 16 or resolution % 16:
        raise ValueError('resolution must be a positive multiple of 16')
    if crop == 'stretch':
        size = (resolution, resolution)
    elif crop == 'center':
        ratio = resolution/min(target.size)
        size = tuple(max(resolution, round(v*ratio)) for v in target.size)
    else:
        raise ValueError('crop must be center or stretch')
    source, target = [im.resize(size, Image.Resampling.LANCZOS) for im in (source, target)]
    mask = resize_mask(mask, size)
    left, top = (size[0]-resolution)//2, (size[1]-resolution)//2
    box = (left, top, left+resolution, top+resolution)
    return tuple(im.crop(box) for im in (source, target, mask))
