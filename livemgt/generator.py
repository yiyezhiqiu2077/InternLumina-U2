"""Mask-guided editing with compact block-level Prefix Attention."""
import torch
from generators.image_generation_generator import generate_image_ar
from infer_t2i_sft import (
    build_sft_user_prefix, build_sft_uncondition_prefix,
    build_sft_edit_dual_cfg_prefixes, DEFAULT_SYSTEM_PROMPTS,
)
from utils.media_layout import make_special_2d, add_break_line_multi_codebook
from livemgt.layout import NEW_LINE


class ConditionedBackbone:
    """One compact backbone call for independently cached CFG branches."""
    _live_is_proxy = True

    def __init__(self, model, prefixes, bbox=(0, 0), cache=False, active_targets=None,
                 cfg_batch=True):
        self._model, self.prefixes, self.bbox = model, prefixes, bbox
        self.cache_enabled, self.cfg_batch = cache, cfg_batch
        self.active_targets, self.caches = active_targets or {}, {}
        self.ready, self.layouts = set(), {}
        self.forward_count, self.processed_tokens = 0, 0

    def __getattr__(self, name):
        return getattr(self._model, name)

    def prepare(self, requests):
        """Resolve fixed branch lengths and size conditions once per request."""
        for name, args in requests:
            if name in self.layouts:
                continue
            p = self.prefixes[name]
            tokens, roles = args['input_ids'], args['type_position_ids']
            if not 0 <= p < tokens.shape[1] or tokens.shape[0] != 1:
                raise ValueError('Expected a single editing sequence with a valid prefix')
            suffix = roles[:, p:]
            image = suffix == 4
            spatial = image & (tokens[:, p:, 0] != NEW_LINE)
            answers, cells = torch.stack((image.sum(), spatial.sum())).tolist()
            n = tokens.shape[1] - p
            active = self.active_targets.get(name)
            if active is None:
                active = torch.zeros_like(roles, dtype=torch.bool)
            self.layouts[name] = dict(prefix=p, target=n, answers=answers, spatial=cells,
                structure=n-cells, heights=active.long()*self.bbox[0], widths=active.long()*self.bbox[1])

    def stats(self):
        return dict(backbone_calls=self.forward_count, processed_tokens=self.processed_tokens,
            condition_cache=self.cache_enabled, cfg_batch=self.cfg_batch,
            effective_tokens={name: dict(prefix_tokens=data['prefix'], target_tokens=data['target'],
                spatial_tokens=data['spatial'], structure_tokens=data['structure'])
                for name, data in self.layouts.items()})

    @torch.no_grad()
    def __call__(self, **kwargs):
        branch = kwargs.pop('cat', 'cond')
        return self.forward_branches([(branch, kwargs)])[branch]

    @torch.no_grad()
    def forward_branches(self, requests):
        from models.internluminau2.inference_backend import Branch, BlockContext
        self.prepare(requests)
        if not self.cfg_batch and len(requests) > 1:
            return {name: self.forward_branches([(name, args)])[name] for name, args in requests}
        ids, types, positions, heights, widths, branches, sizes = [], [], [], [], [], [], []
        offset = 0
        for name, args in requests:
            layout = self.layouts[name]
            p = layout['prefix']
            cached = self.cache_enabled and name in self.ready
            start = p if cached else 0
            tokens, roles = args['input_ids'], args['type_position_ids']
            pos = args.get('position_ids')
            if pos is None:
                pos = torch.arange(tokens.shape[1], device=tokens.device)[None]
            n = tokens.shape[1] - start
            ids.append(tokens[:, start:]); types.append(roles[:, start:]); positions.append(pos[:, start:])
            heights.append(layout['heights'][:, start:]); widths.append(layout['widths'][:, start:])
            branches.append(Branch(name, offset, n, p, args['attention_mask'], cached))
            sizes.append(layout['answers'])
            offset += n
        context = BlockContext(branches, self.caches, self.cache_enabled,
            getattr(self._model, '_live_inference_backend', 'split'))
        hidden = self._model(input_ids=torch.cat(ids, 1), type_position_ids=torch.cat(types, 1),
            position_ids=torch.cat(positions, 1), region_height=torch.cat(heights, 1),
            region_width=torch.cat(widths, 1), live_block_context=context, infer_t2i=True, use_cache=False)
        self.forward_count += 1
        self.processed_tokens += offset
        if self.cache_enabled:
            self.ready.update(name for name, _ in requests)
        return dict(zip((name for name, _ in requests), hidden.split(sizes, dim=1)))


def build_branches(tokenizer, source, region, instruction, sparse=True, device='cuda', dual_cfg=False):
    h, w = region.active.shape
    source = source.to(device)
    ref = add_break_line_multi_codebook(source, h, w, new_number=NEW_LINE)
    media = [(157160, ref)]
    system = DEFAULT_SYSTEM_PROMPTS['single_edit']
    prefixes = [build_sft_user_prefix(tokenizer, system, instruction, media, device)]
    if dual_cfg:
        prefixes.extend(build_sft_edit_dual_cfg_prefixes(tokenizer, system, instruction, media, device))
    else:
        prefixes.append(build_sft_uncondition_prefix(tokenizer, system, device))
    grid = add_break_line_multi_codebook(region.target(source), h, w, new_number=NEW_LINE)
    suffix = torch.cat([make_special_2d(157165, device), make_special_2d(157167, device), grid,
                        make_special_2d(157168, device), make_special_2d(157166, device)])
    st = torch.ones(len(suffix), device=device, dtype=torch.long)
    st[2:-2] = 4
    active = torch.zeros(len(suffix), device=device, dtype=torch.bool)
    active[2:-2].reshape(h, w+1)[:, :w] = region.active.to(device)
    select = region.suffix_indices(sparse).to(device)
    result = []
    for prefix, types in prefixes:
        p = len(prefix)
        result.append(dict(ids=torch.cat((prefix, suffix[select]))[None],
            types=torch.cat((types, st[select]))[None],
            positions=torch.cat((torch.arange(p, device=device), p+select))[None], prefix=p,
            active=torch.cat((torch.zeros(p, device=device, dtype=torch.bool), active[select]))[None]))
    return result


@torch.no_grad()
def generate_edit(model, tokenizer, source, region, instruction, *, sparse=True,
                  condition_cache=True, timesteps=64, cfg_scale=1., temperature=1.,
                  seed=42, ar_kv_cache=True, cfg_text=None, cfg_img=None,
                  cfg_batch=True):
    if (cfg_text is None) != (cfg_img is None):
        raise ValueError('cfg_text and cfg_img must be supplied together')
    dual = cfg_text is not None
    if dual and cfg_scale != 0:
        raise ValueError('Dual CFG requires cfg_scale=0')
    device = next(model.parameters()).device
    if not region.active.any():
        return source.clone(), dict(actual_sampling_rounds=0, backbone_calls=0, processed_tokens=0,
                                    effective_tokens={}, active_positions=0)
    branches = build_branches(tokenizer, source, region, instruction, sparse, device, dual)
    names = ('cond', 'uncond_text', 'uncond_image') if dual else ('cond', 'uncond')
    proxy = ConditionedBackbone(model, {n:b['prefix'] for n,b in zip(names, branches)},
        region.bbox, condition_cache, {n:b['active'] for n,b in zip(names, branches)}, cfg_batch=cfg_batch)
    cond, negative = branches[:2]
    extra = {}
    if dual:
        for stem, b in zip(('uncon_text', 'uncon_image'), branches[1:]):
            extra.update({stem+'_input_ids':b['ids'], stem+'_type_position_ids':b['types'],
                          stem+'_position_ids':b['positions'], stem+'_user_prefix_len':b['prefix']})
    generated, stats = generate_image_ar(proxy, cond['ids'], negative['ids'], cond['types'], negative['types'],
        position_ids=cond['positions'], uncon_position_ids=negative['positions'],
        user_prefix_len=cond['prefix'], media_region_start=cond['prefix']+1,
        uncon_user_prefix_len=negative['prefix'], uncon_media_region_start=negative['prefix']+1,
        code_start=cond['prefix']+1, timesteps=timesteps, cfg_scale=cfg_scale,
        cfg_text=cfg_text, cfg_img=cfg_img, temperature=temperature,
        generator=torch.Generator(device=device).manual_seed(seed), accel_preset='off',
        ar_kv_cache=ar_kv_cache, return_stats=True, **extra)
    generated = generated.reshape(-1,8)
    out = region.scatter(source.to(device), generated) if sparse else generated
    outside = ~region.active.flatten().to(device)
    if not torch.equal(out[outside], source.to(device)[outside]):
        raise RuntimeError('source tokens changed outside R')
    return out, dict(stats, active_positions=int(region.active.sum()), bbox=region.bbox,
                     sparse=sparse, dual_cfg=dual)
