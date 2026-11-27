"""Shared model lifetime and single-case editing for CLI and milestone evaluation."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer

from generators.text_understanding_generator import load_inference_model
from livemgt.generator import build_branches, generate_edit
from livemgt.layout import EditRegion
from livemgt.masks import align_triplet, decode_mask
from livemgt.media import decode_image
from models.internluminau2.dimo import DimoRequest
from scripts.livemgt_encode import encode_image
from utils.generation_utils import setup_seed


def add_inference_options(parser, phase):
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--atoken', required=True)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--crop', choices=['center', 'stretch'], default='center')
    parser.add_argument('--halo', type=int, default=1)
    parser.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--ar-kv-cache', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--moe-backend', choices=['auto', 'grouped', 'split'], default='auto')
    parser.add_argument('--expert-layout', choices=['auto', 'packed', 'split'], default='auto')
    if phase != 'dimo':
        parser.add_argument('--cfg-batch', action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument('--steps', type=int, default=64)
        parser.add_argument('--cfg', type=float, default=1.)
        parser.add_argument('--cfg-text', type=float)
        parser.add_argument('--cfg-img', type=float)
        parser.add_argument('--condition-cache', action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument('--sparse', action=argparse.BooleanOptionalAction, default=True)


def validate_case(args, phase):
    if bool(args.source) == bool(args.source_tokens):
        raise ValueError('Each case needs exactly one source or source_tokens path')
    if args.resolution < 16 or args.resolution % 16 or args.halo < 0 or args.temperature < 0:
        raise ValueError('Invalid resolution, halo or temperature')
    if args.crop not in ('center', 'stretch') or args.mask_dataset not in ('binary', 'magicbrush', 'interedit', 'maskedit'):
        raise ValueError('Invalid crop or mask dataset')
    if phase == 'sft':
        if args.steps <= 0:
            raise ValueError('steps must be positive')
        if (args.cfg_text is None) != (args.cfg_img is None) or (args.cfg_text is not None and args.cfg != 0):
            raise ValueError('Dual CFG requires --cfg 0 and both --cfg-text/--cfg-img')


@dataclass
class InferenceSession:
    model: object
    tokenizer: object
    atoken: object
    loading_seconds: dict

    @classmethod
    def load(cls, checkpoint, atoken, dtype='bf16', moe_backend='auto', expert_layout='auto', cfg_batch=True):
        from atoken_inference.atoken_wrapper import ATokenWrapper
        timings = {}
        torch.cuda.synchronize()
        start = time.perf_counter()
        model = load_inference_model(checkpoint, dtype=torch.bfloat16 if dtype == 'bf16' else torch.float32,
            moe_backend=moe_backend, expert_layout=expert_layout, cfg_batch=cfg_batch)
        torch.cuda.synchronize()
        timings['model'] = time.perf_counter() - start
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        timings['tokenizer'] = time.perf_counter() - start
        start = time.perf_counter()
        wrapper = ATokenWrapper('atoken_inference/configs/atoken-sod.yaml', atoken).cuda().bfloat16().eval().requires_grad_(False)
        torch.cuda.synchronize()
        timings['atoken'] = time.perf_counter() - start
        timings['total'] = sum(timings.values())
        return cls(model, tokenizer, wrapper, timings)


def run_case(session, args, phase):
    """Each call owns its branches/cache; only the loaded models survive the call."""
    validate_case(args, phase)
    setup_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dict(vars(args), phase=phase), indent=2) + '\n')
    start = time.perf_counter()
    with Image.open(args.mask) as image:
        mask = decode_mask(image, args.mask_dataset)
    if args.source:
        with Image.open(args.source) as image:
            image, _, mask = align_triplet(image, image, mask, args.resolution, args.crop)
        image.save(out / 'source.png')
        _, tokens, coords = encode_image(session.atoken, out / 'source.png', args.resolution)
    else:
        data = torch.load(args.source_tokens, map_location='cpu', weights_only=True)
        tokens, coords = data['indices'].cuda(), data['coords'].cuda()
    h, w = int(coords[:, 2].max()) + 1, int(coords[:, 3].max()) + 1
    if (h, w) != (args.resolution // 16,) * 2 or mask.size != (w * 16, h * 16):
        raise ValueError('Offline tokens and mask must already match the configured geometry')
    mask.save(out / 'mask.png')
    region = EditRegion.load(out / 'mask.png', (h, w), args.halo)
    if phase == 'dimo' and not region.mask.any():
        raise ValueError('Empty mask')
    torch.cuda.synchronize()
    preparation_seconds = time.perf_counter() - start
    setup_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if phase == 'sft':
        generated, stats = generate_edit(session.model, session.tokenizer, tokens, region, args.instruction,
            sparse=args.sparse, condition_cache=args.condition_cache, timesteps=args.steps,
            cfg_scale=args.cfg, cfg_text=args.cfg_text, cfg_img=args.cfg_img,
            temperature=args.temperature, seed=args.seed, ar_kv_cache=args.ar_kv_cache,
            cfg_batch=args.cfg_batch)
    else:
        branches = build_branches(session.tokenizer, tokens, region, args.instruction, True, 'cuda')
        with torch.no_grad():
            result = session.model(dimo_request=DimoRequest('sample', branches=branches[:1], bbox=region.bbox,
                temperature=args.temperature, generator=None, ar_kv_cache=args.ar_kv_cache))
        generated = region.scatter(tokens, result['sample'])
        stats = dict(backbone_forwards=result['backbone_forwards'], active_positions=int(region.active.sum()))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    sampling_peak = torch.cuda.max_memory_allocated()
    start = time.perf_counter()
    decode_image(session.atoken, generated, coords).save(out / 'edited.png')
    torch.cuda.synchronize()
    decoding_seconds = time.perf_counter() - start
    torch.save(dict(indices=generated.cpu(), coords=coords.cpu()), out / 'tokens.pt')
    metrics = dict(sampling_seconds=elapsed, preparation_seconds=preparation_seconds,
        decoding_seconds=decoding_seconds, peak_sampling_allocated_bytes=sampling_peak,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), stats=stats)
    if phase == 'sft':
        metrics['generation_seconds'] = elapsed
    else:
        metrics.update(seconds=elapsed, **stats)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def single_image_main(phase):
    parser = argparse.ArgumentParser()
    add_inference_options(parser, phase)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--source')
    source.add_argument('--source-tokens', help='Official indices/coords file with an already aligned pixel mask')
    parser.add_argument('--mask', required=True)
    parser.add_argument('--mask-dataset', choices=['binary', 'magicbrush', 'interedit', 'maskedit'], default='binary')
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        validate_case(args, phase)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(8)
    setup_seed(args.seed)
    session = InferenceSession.load(args.checkpoint, args.atoken, args.dtype,
        moe_backend=getattr(args, 'moe_backend', 'auto'), expert_layout=getattr(args, 'expert_layout', 'auto'),
        cfg_batch=getattr(args, 'cfg_batch', True))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'loading.json').write_text(json.dumps(session.loading_seconds, indent=2) + '\n')
    run_case(session, args, phase)
