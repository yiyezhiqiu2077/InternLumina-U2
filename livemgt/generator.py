"""Sparse editing with identical live-prefix and cached-prefix target paths."""
import torch
from generators.image_generation_generator import generate_image_ar, _make_compat_cache, _cache_layers
from infer_t2i_sft import (
    build_sft_user_prefix, build_sft_uncondition_prefix,
    build_sft_edit_dual_cfg_prefixes, DEFAULT_SYSTEM_PROMPTS,
)
from utils.media_layout import make_special_2d, add_break_line_multi_codebook
from livemgt.layout import NEW_LINE


class ConditionedBackbone:
    """Request-local immutable prefix KV; target computation is shared by both modes."""
    def __init__(self, model, prefixes, bbox, cache=False, active_targets=None):
        self._model = model
        self.prefixes = prefixes
        self.bbox = bbox
        self.cache_enabled = cache
        self.active_targets = active_targets or {}
        self.caches = {}
        self.trace = []

    def __getattr__(self, name):
        return getattr(self._model, name)

    def _prefill(self, ids, types, pos, mask, length):
        cache = _make_compat_cache()
        self._model.model(
            input_ids=ids[:, :length], type_position_ids=types[:, :length],
            position_ids=pos[:, :length], attention_mask=mask[:, :, :length, :length],
            use_cache=True, past_key_values=cache,
        )
        keys, values = _cache_layers(cache)
        return tuple(keys), tuple(values)

    @torch.no_grad()
    def __call__(self, **kwargs):
        branch = kwargs.pop('cat', 'cond')
        p = self.prefixes[branch]
        ids, types = kwargs['input_ids'], kwargs['type_position_ids']
        pos, mask = kwargs['position_ids'], kwargs['attention_mask']
        # Both modes prefill prefix separately. Only the lifetime differs.
        if self.cache_enabled:
            if branch not in self.caches:
                self.caches[branch] = self._prefill(ids, types, pos, mask, p)
            keys, values = self.caches[branch]
        else:
            keys, values = self._prefill(ids, types, pos, mask, p)
        # DynamicCache.update is in-place; never pass the saved container to a target call.
        step_cache = _make_compat_cache()
        for layer, (key, value) in enumerate(zip(keys, values)):
            step_cache.update(key, value, layer)
        kwargs.update(
            input_ids=ids[:, p:], type_position_ids=types[:, p:],
            position_ids=pos[:, p:], attention_mask=mask[:, :, p:, :],
            use_cache=True, past_key_values=step_cache,
        )
        spatial = self.active_targets.get(branch)
        if spatial is None:
            spatial = (types == 4) & (ids[:, :, 0] != NEW_LINE)
        spatial = spatial[:, p:]
        kwargs['region_height'] = spatial.long() * self.bbox[0]
        kwargs['region_width'] = spatial.long() * self.bbox[1]
        hidden = self._model(**kwargs)
        self.trace.append(dict(branch=branch, query_length=ids.shape[1]-p,
                               prefix_length=p, cached=self.cache_enabled))
        return hidden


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
                  condition_cache=False, timesteps=64, cfg_scale=1., temperature=1.,
                  seed=42, ar_kv_cache=False, cfg_text=None, cfg_img=None):
    if (cfg_text is None) != (cfg_img is None):
        raise ValueError('cfg_text and cfg_img must be supplied together')
    dual = cfg_text is not None
    if dual and cfg_scale != 0:
        raise ValueError('Dual CFG requires cfg_scale=0')
    device = next(model.parameters()).device
    if not region.active.any():
        return source.clone(), dict(trace=[], active_positions=0)
    branches = build_branches(tokenizer, source, region, instruction, sparse, device, dual)
    names = ('cond', 'uncond_text', 'uncond_image') if dual else ('cond', 'uncond')
    proxy = ConditionedBackbone(model, {n:b['prefix'] for n,b in zip(names, branches)},
        region.bbox, condition_cache, {n:b['active'] for n,b in zip(names, branches)})
    cond, negative = branches[:2]
    extra = {}
    if dual:
        for stem, b in zip(('uncon_text', 'uncon_image'), branches[1:]):
            extra.update({stem+'_input_ids':b['ids'], stem+'_type_position_ids':b['types'],
                          stem+'_position_ids':b['positions'], stem+'_user_prefix_len':b['prefix']})
    generated = generate_image_ar(proxy, cond['ids'], negative['ids'], cond['types'], negative['types'],
        position_ids=cond['positions'], uncon_position_ids=negative['positions'],
        user_prefix_len=cond['prefix'], media_region_start=cond['prefix']+1,
        uncon_user_prefix_len=negative['prefix'], uncon_media_region_start=negative['prefix']+1,
        code_start=cond['prefix']+1, timesteps=timesteps, cfg_scale=cfg_scale,
        cfg_text=cfg_text, cfg_img=cfg_img, temperature=temperature,
        generator=torch.Generator(device=device).manual_seed(seed), accel_preset='off',
        ar_kv_cache=ar_kv_cache, **extra).reshape(-1,8)
    out = region.scatter(source.to(device), generated) if sparse else generated
    outside = ~region.active.flatten().to(device)
    if not torch.equal(out[outside], source.to(device)[outside]):
        raise RuntimeError('source tokens changed outside R')
    return out, dict(trace=proxy.trace, active_positions=int(region.active.sum()), bbox=region.bbox,
                     condition_cache=condition_cache, sparse=sparse, dual_cfg=dual)
