"""Compact, inference-only Prefix Attention and post-expert-weighted Grouped GEMM."""
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn


def configure(model, backend='auto', expert_layout='auto'):
    """Layout conversion is independent of the inference compute backend."""
    dtype = model.model.word_embeddings.weight.dtype
    if backend == 'auto':
        backend = 'grouped' if dtype == torch.bfloat16 else 'split'
    if backend == 'grouped' and dtype != torch.bfloat16:
        raise ValueError('Grouped inference requires BF16; use auto/split for FP32')
    if dtype == torch.bfloat16:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if backend not in ('grouped', 'split') or expert_layout not in ('auto', 'packed', 'split'):
        raise ValueError('Invalid MoE inference backend/layout')
    from .modeling_internluminau2 import LLaDA2MoeExperts, LLaDA2MoeMLP
    for layer in model.model.layers:
        block = layer.mlp
        if not hasattr(block, 'experts'):
            continue
        want_packed = expert_layout == 'packed' or (expert_layout == 'auto' and backend == 'grouped')
        if want_packed and isinstance(block.experts, nn.ModuleList):
            with torch.device('meta'):
                packed = LLaDA2MoeExperts(block.config)
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                weight = torch.stack([getattr(e, name).weight.detach() for e in block.experts])
                setattr(packed, name, nn.Parameter(weight, requires_grad=False))
            block.experts = packed.eval()
        elif not want_packed and not isinstance(block.experts, nn.ModuleList):
            packed = block.experts
            experts = []
            for index in range(packed.num_experts):
                with torch.device('meta'):
                    expert = LLaDA2MoeMLP(block.config, intermediate_size=block.config.moe_intermediate_size)
                for name in ('gate_proj', 'up_proj', 'down_proj'):
                    getattr(expert, name).weight = nn.Parameter(getattr(packed, name)[index], requires_grad=False)
                experts.append(expert)
            block.experts = nn.ModuleList(experts).eval()
        if backend == 'grouped' and isinstance(block.experts, nn.ModuleList):
            raise ValueError('Grouped GEMM requires packed experts; select auto/packed layout')
        def inference_moe(self, hidden, compute_backend=backend):
            if self.training or torch.is_grad_enabled():
                raise RuntimeError('Inference backend cannot be used for training')
            output, indices, scores = routed_mlp(self, hidden, compute_backend)
            return output, (scores.to(hidden.dtype).view(*hidden.shape[:2], -1),
                            indices.view(*hidden.shape[:2], -1))
        block.forward = MethodType(inference_moe, block)
    model._live_inference_backend = backend
    packed = any(hasattr(layer.mlp, 'experts') and not isinstance(layer.mlp.experts, nn.ModuleList)
                 for layer in model.model.layers)
    model._live_expert_layout = 'packed' if packed else 'split'
    model.config.model_type = 'llada2_moe_veomni' if packed else 'llada2_moe'
    return model


def routed_mlp(block, x, backend):
    indices, weights, scores = block.gate(x)
    flat = x.reshape(-1, x.shape[-1])
    if backend == 'grouped':
        from veomni.ops.group_gemm.kernel.group_gemm import group_gemm_same_nk
        from veomni.ops.group_gemm.kernel.moe import expert_histogram, moe_scatter
        if flat.dtype != torch.bfloat16:
            raise ValueError('Grouped inference currently requires BF16; select split for FP32')
        experts = block.experts
        counts = expert_histogram(indices, experts.num_experts)
        dispatch = indices.flatten().argsort(stable=True).argsort().int().view_as(indices)
        ordered = moe_scatter(flat, dispatch)
        boundaries = counts.cumsum(0)
        def gemm(value, weight):
            return group_gemm_same_nk(value.contiguous(), weight, boundaries,
                                      max_M=ordered.shape[0], transpose_b=True)
        activated = experts.act_fn(gemm(ordered, experts.gate_proj)) * gemm(ordered, experts.up_proj)
        output = gemm(activated, experts.down_proj)
        # Original split semantics: BF16 expert output, FP32 routing multiply
        # AFTER down projection, then FP32 reduction over the selected experts.
        selected = output[dispatch.long()].float()
        y = (selected * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    elif isinstance(block.experts, nn.ModuleList):
        y = block.moe_infer(flat, indices, weights)
    else:
        # Compatibility backend for a checkpoint already stored as packed experts.
        order = indices.flatten().argsort()
        ids = indices.flatten()[order]
        sorted_x = flat[order // indices.shape[-1]]
        counts = torch.bincount(ids, minlength=block.experts.num_experts).tolist()
        output = torch.empty_like(sorted_x)
        start = 0
        for expert, count in enumerate(counts):
            if count:
                output[start:start+count] = block.experts(sorted_x[start:start+count], expert_idx=expert)
            start += count
        restored = torch.empty_like(output)
        restored[order] = output
        y = (restored.reshape(*indices.shape, -1).float() * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    y = y.reshape_as(x)
    if block.config.num_shared_experts is not None:
        y = y + block.shared_experts(x)
    return y, indices, scores


@dataclass
class Branch:
    name: str
    start: int
    length: int
    prefix: int
    mask: torch.Tensor
    cached: bool


@dataclass
class BlockContext:
    branches: list
    caches: dict
    capture: bool
    backend: str


def forward(backbone, ids, types, positions, context, region_height=None, region_width=None):
    """One backbone call; all dense operators see only valid, compact tokens."""
    if backbone.training or torch.is_grad_enabled():
        raise RuntimeError('Block condition caching is an eval/no_grad interface')
    from .modeling_internluminau2 import apply_rotary_pos_emb, repeat_kv
    image = (types == 2) | (types == 4)
    x = torch.empty((*ids.shape[:2], backbone.config.hidden_size), device=ids.device,
                    dtype=backbone.word_embeddings.weight.dtype)
    x[~image] = backbone.word_embeddings(ids[..., 0][~image])
    tokens = ids[image]
    image_embeddings = torch.cat([embedding(tokens[:, i]) for i, embedding in enumerate(backbone.img_embeddings)], -1)
    x[image] = backbone.img_embeddings_proj(image_embeddings)
    if region_height is not None and region_width is not None:
        active = (types == 4) & (region_height > 0) & (region_width > 0) & (ids[..., 0] != 5001)
        if active.any():
            x[active] += backbone.region_conditioning(region_height[active], region_width[active]).to(x.dtype)
    embeddings = x
    cos, sin = backbone.rotary_emb(x, positions)
    if getattr(backbone.config, 'live_token_type_rope', True):
        roles = torch.zeros_like(types)
        roles[types == 2], roles[types == 4] = 1, 2
        phase = backbone.rotary_emb.type_phase[roles].float()
        phase = torch.cat((phase, phase), -1)
        dc, ds = phase.cos().to(cos.dtype), phase.sin().to(sin.dtype)
        cos, sin = cos * dc - sin * ds, sin * dc + cos * ds
    for layer_index, layer in enumerate(backbone.layers):
        attention = layer.attention
        normalized = layer.input_layernorm(x)
        qkv = attention.query_key_value(normalized).view(
            1, x.shape[1], attention.num_heads + 2*attention.num_key_value_heads, attention.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.split(
            (attention.num_heads, attention.num_key_value_heads, attention.num_key_value_heads), -2)]
        q, k = apply_rotary_pos_emb(attention.query_layernorm(q), attention.key_layernorm(k), cos, sin, positions)
        attended = []
        for branch in context.branches:
            a, n, p = branch.start, branch.length, branch.prefix
            qb, kb, vb = q[:, :, a:a+n], k[:, :, a:a+n], v[:, :, a:a+n]
            if branch.cached:
                pk, pv = context.caches[branch.name][layer_index]
                keys, values = torch.cat((pk, kb), 2), torch.cat((pv, vb), 2)
                target_start = 0
            else:
                if context.capture:
                    # Clone removes the backing joint Target allocation/lifetime.
                    context.caches.setdefault(branch.name, {})[layer_index] = (
                        kb[:, :, :p].detach().contiguous().clone(), vb[:, :, :p].detach().contiguous().clone())
                keys, values, target_start = kb, vb, p
            keys = repeat_kv(keys, attention.num_key_value_groups).contiguous()
            values = repeat_kv(values, attention.num_key_value_groups).contiguous()
            pieces = []
            if not branch.cached and p:
                pieces.append(F.scaled_dot_product_attention(qb[:, :, :p].contiguous(), keys[:, :, :p],
                    values[:, :, :p], attn_mask=branch.mask[:, :, :p, :p], dropout_p=0.))
            pieces.append(F.scaled_dot_product_attention(qb[:, :, target_start:].contiguous(), keys,
                values, attn_mask=branch.mask[:, :, p:, :], dropout_p=0.))
            attended.append(torch.cat(pieces, 2).transpose(1, 2).reshape(1, n, -1))
        x = x + attention.dense(torch.cat(attended, 1))
        normalized = layer.post_attention_layernorm(x)
        if hasattr(layer.mlp, 'gate'):
            delta = routed_mlp(layer.mlp, normalized, context.backend)[0]
        else:
            delta = layer.mlp(normalized)
        x = x + delta
    return backbone.norm(x), embeddings
