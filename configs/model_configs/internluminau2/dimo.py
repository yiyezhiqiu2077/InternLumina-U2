"""DiMO actions executed inside the root model's FSDP2 forward lifetime.

This helper is copied with HF exports. Standard U2 forwards never call it.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DimoRequest:
    """Opaque request: keep probability differences FP32 under FSDP input casting."""
    def __init__(self, action, **kwargs):
        self.action = action
        self.__dict__.update(kwargs)


def _hidden(model, branch, request, routers=False):
    from generators.text_understanding_generator import build_t2i_attention_mask_4d
    dtype = model.model.word_embeddings.weight.dtype
    mask = build_t2i_attention_mask_4d(branch['types'], branch['prefix'], branch['prefix']+1,
                                      branch['ids'].device, dtype)
    active = branch['active']
    outputs = model.model(input_ids=branch['ids'], type_position_ids=branch['types'],
        position_ids=branch['positions'], attention_mask=mask, use_cache=False,
        region_height=active.long()*request.bbox[0], region_width=active.long()*request.bbox[1],
        output_router_logits=routers)
    # Native EP combine may return FP32. The AR projection follows its own
    # gathered parameter dtype, including the explicit FP32 inference option.
    spatial = outputs[0][active].to(model.multi_codebook_head.condition_proj.weight.dtype)
    return spatial, outputs[2] if routers else None


def _logits(model, hidden, history):
    # Every model uses its own embedding weights with the SAME sampled history.
    embeddings = [model.model.img_embeddings[c](history[:, c]) for c in range(7)]
    states = model.multi_codebook_head(hidden, torch.stack(embeddings, dim=1))
    return torch.stack([head(states[:, c]) for c, head in enumerate(model.lm_img_head)], dim=1)


def _chunks(indices, size):
    return indices.split(size)


def _balance(model, routers):
    from .modeling_internluminau2 import load_balancing_loss_func
    if not routers:
        return model.model.norm.weight.new_zeros(())
    losses = [load_balancing_loss_func(scores, model.config.num_experts, indices)
              for scores, indices in routers]
    return sum(losses)/len(losses)


def forward_dimo(model, request):
    r = request
    if r.action == 'sample':
        if torch.is_grad_enabled():
            raise RuntimeError('DiMO sample must run under torch.no_grad()')
        from generators.image_generation_generator import _ar_head_sample
        hidden, _ = _hidden(model, r.branches[0], r)
        sampled, _ = _ar_head_sample(model, model.multi_codebook_head.condition_proj(hidden),
            temperature=r.temperature, generator=r.generator, use_kv_cache=r.ar_kv_cache)
        return dict(sample=sampled, backbone_forwards=1)

    if r.action == 'teacher':
        from livemgt.dimo.core import codebook_js
        if torch.is_grad_enabled():
            raise RuntimeError('Teacher must be frozen during DiMO')
        hidden = [_hidden(model, b, r)[0] for b in r.branches]
        guided = hidden[0]
        if r.dual_cfg:
            guided = guided + r.cfg_text*(hidden[0]-hidden[1]) + r.cfg_image*(hidden[0]-hidden[2])
        else:
            guided = (1+r.cfg_scale)*guided - r.cfg_scale*hidden[-1]
        evidence = torch.zeros(len(guided), device=guided.device, dtype=torch.float32)
        if r.evidence:
            # Null-text retains the reference; complete R is evaluated before Q loss.
            for ix in _chunks(torch.arange(len(guided), device=guided.device), r.chunk_size):
                evidence[ix] = codebook_js(_logits(model, hidden[0][ix], r.history[ix]),
                                            _logits(model, hidden[1][ix], r.history[ix]))
        probability = torch.cat([_logits(model, guided[ix], r.history[ix]).float().softmax(-1)
                                 for ix in _chunks(r.q.nonzero().flatten(), r.chunk_size)])
        return dict(probability=probability, evidence=evidence)

    if r.action == 'predict':
        if torch.is_grad_enabled():
            raise RuntimeError('Auxiliary prediction must not build a Student-stage graph')
        hidden, _ = _hidden(model, r.branches[0], r)
        return dict(probability=torch.cat([_logits(model, hidden[ix], r.history[ix]).float().softmax(-1)
                    for ix in _chunks(r.q.nonzero().flatten(), r.chunk_size)]))

    if r.action not in ('student_loss', 'aux_loss'):
        raise ValueError(r.action)
    hidden, routers = _hidden(model, r.branches[0], r, routers=r.moe_weight != 0)
    q_indices = r.q.nonzero().flatten()
    loss = hidden.new_zeros((), dtype=torch.float32)
    gt_ce = loss.clone()
    # Checkpoint the whole head+vocabulary calculation to avoid retaining all
    # R x 8 x 4096 logits. Backbone states are reused for the separate GT head.
    for offset in range(0, len(q_indices), r.chunk_size):
        ix = q_indices[offset:offset+r.chunk_size]
        if r.action == 'student_loss':
            direction = r.direction[offset:offset+len(ix)]
            weight = r.weights[ix]
            capture = getattr(r, 'capture', None) if offset == 0 else None
            def term(h, history, d, w, capture=capture):
                z = _logits(model, h, history).float()
                if capture is not None and 'logits' not in capture:
                    capture.update(logits=z[:1].detach().cpu(), direction=d[:1].detach().cpu(),
                                   weights=w[:1].detach().cpu(), q_count=len(q_indices))
                    z.register_hook(lambda grad: capture.update(gradient=grad[:1].detach().cpu()))
                return (0.5*((z-z.detach())+d.detach().float()).square().sum(-1)
                        * w.float()[:, None]).sum() / (8*len(q_indices))
            loss = loss + checkpoint(term, hidden[ix], r.history[ix], direction, weight, use_reentrant=False)
        else:
            def term(h, history):
                z = _logits(model, h, history).float()
                return F.cross_entropy(z.reshape(-1, z.shape[-1]), history.reshape(-1),
                    label_smoothing=r.label_smoothing, reduction='sum') / (8*len(q_indices))
            loss = loss + checkpoint(term, hidden[ix], r.history[ix], use_reentrant=False)
    if r.action == 'student_loss' and r.gt_weight:
        gt_indices = r.original.nonzero().flatten()
        for ix in _chunks(gt_indices, r.chunk_size):
            def gt_term(h, history):
                z = _logits(model, h, history).float()
                return F.cross_entropy(z.reshape(-1, z.shape[-1]), history.reshape(-1),
                                       reduction='sum') / (8*len(gt_indices))
            gt_ce = gt_ce + checkpoint(gt_term, hidden[ix], r.ground_truth[ix], use_reentrant=False)
    balance = _balance(model, routers)
    total = loss + (r.gt_weight*gt_ce if r.action == 'student_loss' else 0) + r.moe_weight*balance
    # Native U2 conditional-head participation keeps FSDP collective schedules aligned.
    total = total + model._make_head_dummy()
    return dict(loss=total, main=loss.detach(), gt_ce=gt_ce.detach(), moe=balance.detach())
