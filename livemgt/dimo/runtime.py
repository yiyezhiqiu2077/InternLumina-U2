"""Sharded EMA, idle optimizer offload, and VeOmni model construction."""
import torch
from torch.distributed.tensor import DTensor, Shard
from veomni.models import build_foundation_model
from veomni.distributed.torch_parallelize import build_parallelize_model
from livemgt.checkpoints import validate_layout


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def build_model(path, role, config):
    validate_layout(path, packed=True)
    trainable = role != 'teacher'
    cpu_offload = config['execution_mode'] == 'cpu_offload'
    model = build_foundation_model(path, torch_dtype='float32' if trainable else 'bfloat16',
        attn_implementation='sdpa', moe_implementation='fused', init_device='meta')
    model.requires_grad_(trainable)
    model = build_parallelize_model(model, weights_path=path, init_device='meta',
        enable_mixed_precision=trainable,
        enable_gradient_checkpointing=trainable and config['gradient_checkpointing'],
        enable_full_shard=True, broadcast_model_weights_from_rank0=True,
        fsdp2_cpu_offload=cpu_offload,
        fsdp2_forward_dtype='bfloat16' if not trainable else None)
    model._live_cpu_offload = cpu_offload
    return model.train(trainable)


def persistent_buffers(model):
    for prefix, module in model.named_modules():
        for name, buffer in module._buffers.items():
            if buffer is not None and name not in module._non_persistent_buffers_set:
                yield (prefix+'.' if prefix else '')+name, buffer


class ShardEMA:
    def __init__(self, model, device='cpu', initialize=True):
        self.device = device
        self.values = {name: local(p.detach()).to(device=device, dtype=torch.float32).clone()
                       for name, p in model.named_parameters()} if initialize else {}
        self.buffers = {name: local(b.detach()).cpu().clone() for name, b in persistent_buffers(model)}
        # Store native shard geometry, including the separately sliced EP axis.
        self.layout = {}
        specs = getattr(model, '_fqn2spec_info', {}) or {}
        for name, p in model.named_parameters():
            entry = dict(shape=tuple(p.shape), offsets=[0]*p.ndim)
            if isinstance(p, DTensor):
                from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
                _, offsets = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
                entry['offsets'] = list(offsets)
            if name in specs and isinstance(specs[name].placement, Shard):
                spec = specs[name]
                ep_mesh = spec.ep_fsdp_mesh['ep']
                ep_rank = ep_mesh.get_local_rank()
                entry['shape'] = (p.shape[0]*ep_mesh.size(), *p.shape[1:])
                entry['offsets'][0] += ep_rank*p.shape[0]
            self.layout[name] = entry

    @torch.no_grad()
    def update(self, model, decay, completed, warmup=True):
        rate = min(decay, (1+completed)/(10+completed)) if warmup else decay
        for name, p in model.named_parameters():
            self.values[name].mul_(rate).add_(local(p.detach()).to(self.device, torch.float32), alpha=1-rate)
        self.buffers = {name: local(b.detach()).cpu().clone() for name, b in persistent_buffers(model)}
        return rate

    def state_dict(self):
        return dict(values={k:v.cpu() for k,v in self.values.items()}, buffers=self.buffers, layout=self.layout)

    def load_state_dict(self, state):
        if state['layout'] != self.layout:
            raise ValueError('Local EMA resume requires identical sharding topology')
        self.values = {k:v.to(self.device) for k,v in state['values'].items()}
        self.buffers = state['buffers']


def optimizer_parts(optimizer):
    return optimizer.optimizers_dict.values() if getattr(optimizer, '_is_multi_optimizer', False) else [optimizer]


def build_scheduler(optimizer, warmup):
    from veomni.optim.lr_scheduler import MultiLRScheduler
    if getattr(optimizer, '_is_multi_optimizer', False):
        return MultiLRScheduler({key:build_scheduler(opt, warmup) for key,opt in optimizer.optimizers_dict.items()})
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n:min(1.,(n+1)/max(1,warmup)))


class IdleOptimizer:
    """Move idle Adam states only; parameters retain native FSDP ownership."""
    def __init__(self, optimizer, enabled=False):
        self.optimizer = optimizer
        cpu_parameters = all(p.device.type == 'cpu' for opt in optimizer_parts(optimizer) for group in opt.param_groups for p in group['params'])
        self.enabled, self.metadata = enabled and not cpu_parameters, {}

    def offload(self):
        if not self.enabled or self.metadata:
            return
        torch.cuda.synchronize()
        for opt in optimizer_parts(self.optimizer):
            for p, state in opt.state.items():
                for key, tensor in list(state.items()):
                    if isinstance(tensor, torch.Tensor) and tensor.device.type == 'cuda':
                        meta = dict(device=tensor.device)
                        if isinstance(tensor, DTensor):
                            meta.update(mesh=tensor.device_mesh, placements=tensor.placements,
                                        shape=tensor.shape, stride=tensor.stride())
                        self.metadata[opt, p, key] = meta
                        state[key] = local(tensor).cpu()
        torch.cuda.empty_cache()

    def restore(self):
        for (opt, p, key), meta in self.metadata.items():
            value = opt.state[p][key].to(meta['device'])
            if 'mesh' in meta:
                value = DTensor.from_local(value, meta['mesh'], meta['placements'], run_check=False,
                                          shape=meta['shape'], stride=meta['stride'])
            opt.state[p][key] = value
        self.metadata.clear()


def snapshot(model, limit=8):
    values = {}
    for name, p in model.named_parameters():
        if any(key in name for key in ('type_phase', 'region_conditioning', 'gate.weight', 'experts.gate_proj',
                                        'img_embeddings.0', 'lm_img_head.0', 'query_key_value.weight')):
            values[name] = dict(parameter=local(p.detach()).flatten()[:limit].cpu().clone(),
                gradient=None if p.grad is None else local(p.grad.detach()).flatten()[:limit].cpu().clone(),
                grad_norm=None if p.grad is None else local(p.grad.detach()).float().norm().cpu(),
                shape=tuple(p.shape), dtype=str(p.dtype))
    return values


def resource_budget(paths, output, cpu_offload, phase='dimo', local_ranks=1, world=1, checkpoint_keep=2):
    """Conservative lower bound before allocating full training state."""
    import math
    import shutil
    from pathlib import Path
    from safetensors import safe_open
    counts={}
    for role,path in paths.items():
        count=0
        for file in Path(path).glob('*.safetensors'):
            with safe_open(file,framework='pt') as handle:
                count+=sum(math.prod(handle.get_slice(key).get_shape()) for key in handle.keys())
        if not count:raise ValueError(f'No weight tensors at {path}')
        counts[role]=count
    p=counts.get('student',counts.get('base'))
    if phase=='dimo':
        a,teacher=counts['auxiliary'],counts['teacher']
        host=16*p+12*a+2*teacher+4*max(p,a)
        checkpoint=16*p+12*a
    else:
        host,checkpoint=20*p,16*p
    available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    directory=Path(output).resolve()
    while not directory.exists():directory=directory.parent
    free=shutil.disk_usage(directory).free
    need=math.ceil(host*local_ranks/world)
    reserve=16*1024**3
    from livemgt.training_state import checkpoint_disk_plan, retained_checkpoint_sizes
    checkpoint_root=Path(output)/'checkpoints' if phase=='sft' else Path(output)
    retained=retained_checkpoint_sizes(checkpoint_root,phase)
    protected=sum(size for _,size,protected in retained[max(1,checkpoint_keep):] if protected)
    values=dict(checkpoint_retention=checkpoint_disk_plan(checkpoint,checkpoint_keep,protected),
        host_reserve_bytes=reserve,weight_elements=counts,minimum_host_peak_bytes_per_node=need,
        host_available_bytes=available,minimum_checkpoint_bytes=checkpoint,disk_free_bytes=free,
        cpu_offload=cpu_offload,excludes='framework, pinned copies, activations and extra DCP staging memory')
    errors=[]
    if cpu_offload and need+reserve>available:errors.append('FP32 CPU Adam/EMA lower bound exceeds available host RAM')
    if checkpoint>free:errors.append('One full native DCP plus sharded EMA exceeds free disk')
    if errors:raise RuntimeError('; '.join(errors)+'; resources='+__import__('json').dumps(values))
    return values
