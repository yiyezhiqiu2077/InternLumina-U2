"""Spatial CBC kernels; G/W adapted from Shi-qingyu/EditMGT src/dimo/core.py.

Original geometry and sampling: CC-BY-4.0, see licenses/EditMGT-LICENSE.
Changes: independent G/W/J switches and eight-codebook conditional evidence.
"""
import math
import torch
import torch.nn.functional as F


def pseudo_mask(region, ratio, weights=None):
    """Sample an exact-size pseudo mask, optionally without replacement by weight."""
    flat = region.flatten(1)
    if (~flat.any(1)).any():
        raise ValueError('Empty generation region')
    if ratio.shape != (len(region),) or not torch.isfinite(ratio).all() or ((ratio < 0) | (ratio > 1)).any():
        raise ValueError('Expected one finite mask ratio in [0,1] per sample')
    count = (flat.sum(1) * ratio).round().long().clamp_min(1)
    if weights is None:
        # Uniform exact-count sampling, matching SFT/upstream DiMO's mask counts.
        order = torch.rand_like(flat.float()).masked_fill(~flat, 2).argsort(1).argsort(1)
    else:
        if weights.shape != region.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Pseudo-mask weights must be finite, nonnegative and match the region')
        flat_weights = weights.float().flatten(1).masked_fill(~flat, 0)
        if ((flat_weights > 0).sum(1) < count).any():
            raise ValueError('Pseudo-mask weights must be positive for enough generation tokens')
        # Gumbel top-k is weighted sampling without replacement. Ranking supports
        # a different exact mask count per sample without a Python batch loop.
        uniform = torch.rand_like(flat_weights).clamp_(min=torch.finfo(torch.float32).tiny,
                                                        max=1 - torch.finfo(torch.float32).eps)
        score = flat_weights.clamp_min(torch.finfo(torch.float32).tiny).log()
        score = score - (-uniform.log()).log()
        order = score.masked_fill(~flat, -torch.inf).argsort(1, descending=True).argsort(1)
    q = (order < count[:, None]) & flat
    return q.reshape_as(region)


def signed_mask_distance(mask, region):
    """Discrete signed distance to a mask boundary on the token grid.

    Positive values are inside ``mask`` and negative values are in the exterior
    part of ``region``. Distances use an 8-connected (chessboard) metric, which
    is inexpensive on GPU and matches the square token receptive field. The two
    token bands adjacent to the boundary have magnitudes 0.5.
    """
    if mask.shape != region.shape or mask.ndim != 3:
        raise ValueError('Mask and generation region must have matching [B,H,W] shapes')
    mask, region = mask.bool(), region.bool()
    if (mask & ~region).any():
        raise ValueError('The original mask must be a subset of the generation region')
    distance = torch.zeros(mask.shape, device=mask.device, dtype=torch.float32)
    current = mask
    # A fixed bound avoids a device-to-host synchronization at every erosion.
    for depth in range(max(mask.shape[-2:])):
        eroded = -F.max_pool2d(-F.pad(current[:, None].float(), (1, 1, 1, 1)), 3, stride=1)
        eroded = eroded[:, 0].bool()
        distance.masked_fill_(current & ~eroded, depth + 0.5)
        current = eroded
    covered = mask
    for depth in range(max(mask.shape[-2:])):
        expanded = F.max_pool2d(covered[:, None].float(), 3, stride=1, padding=1)[:, 0].bool()
        band = expanded & ~covered & region
        distance.masked_fill_(band, -(depth + 0.5))
        covered = expanded
    if (region & ~mask & distance.eq(0)).any():
        raise ValueError('Generation region contains tokens unreachable from the edit mask')
    return distance



def geometry(original, region, config):
    distance = signed_mask_distance(original, region)
    return (config['core_weight'] * (original & (distance >= config['core_margin'])).float()
            + config['boundary_weight'] * torch.exp(-distance.abs() / config['boundary_sigma'])).masked_fill(~region, 0)


def draw_q(original, region, config):
    weights = geometry(original, region, config) if config['G'] else None
    ratio = torch.cos(torch.rand(len(region), device=region.device) * math.pi / 2)
    return pseudo_mask(region, ratio, weights), ratio


def cbc_weights(original, region, evidence, config):
    weights = geometry(original, region, config) if config['W'] else region.float()
    if config['J']:
        weights = weights + config['evidence_weight'] * evidence.float()
    weights = weights.masked_fill(~region, 0)
    return weights * (region.flatten(1).sum(1) / weights.flatten(1).sum(1))[:, None, None]


def codebook_js(conditional, unconditional):
    """[N,8,V] -> [N], JS / log(2), averaged over eight codebooks."""
    c, u = conditional.float().log_softmax(-1), unconditional.float().log_softmax(-1)
    m = torch.logaddexp(c, u) - math.log(2)
    return (0.5 * (c.exp() * (c-m) + u.exp() * (u-m)).sum(-1).mean(-1)
            / math.log(2)).clamp(0, 1)


def fkl_injection(logits, direction):
    z = logits.float()
    return 0.5 * ((z-z.detach()) + direction.detach().float()).square().sum(-1)
