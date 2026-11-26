"""Parameter-only native FSDP2/EP/CPU-Adam DCP exercise; no DiMO/model experiment."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard
from safetensors.torch import save_file
from veomni.distributed.parallel_state import init_parallel_state
from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.optim import build_optimizer
from veomni.checkpoint import build_checkpointer
from veomni.checkpoint.checkpointer import OptimizerState
from livemgt.dimo.runtime import ShardEMA, local, optimizer_parts
from livemgt.training_state import publication, metadata, topology, rng_state, restore_rng, read_metadata, check_resume, resolve_checkpoint


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.empty(4,4,4))
    def forward(self):return self.weight.square().sum()


class FixtureBlock(torch.nn.Module):
    def __init__(self):super().__init__();self.experts=Experts()
    def forward(self):return self.experts()


class Fixture(torch.nn.Module):
    _no_split_modules=['FixtureBlock']
    def __init__(self):
        super().__init__();self.block=FixtureBlock();self.dense=torch.nn.Parameter(torch.empty(4))
        self.config=SimpleNamespace(tie_word_embeddings=False)
    def get_parallel_plan(self):return ParallelPlan(ep_plan={'block.experts.weight':Shard(0)})
    def forward(self, marker):return self.block()+self.dense.square().sum()+marker.sum()*0


def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size()
    init_parallel_state(dp_size=world,dp_shard_size=world,ep_size=2,dp_mode='fsdp2',device_type='cuda')
    root=Path(os.environ['STATE_TEST_OUTPUT']);root.mkdir(parents=True,exist_ok=True)
    if rank==0:
        (root/'init').mkdir(exist_ok=True)
        save_file({'block.experts.weight':torch.arange(64,dtype=torch.float32).reshape(4,4,4)/64,
                   'dense':torch.arange(4,dtype=torch.float32)},str(root/'init/model.safetensors'))
    dist.barrier()
    with torch.device('meta'):model=Fixture()
    model=build_parallelize_model(model,weights_path=str(root/'init'),init_device='meta',enable_mixed_precision=True,
        enable_gradient_checkpointing=False,broadcast_model_weights_from_rank0=True,fsdp2_cpu_offload=True)
    opt=build_optimizer(model,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01,fused=False,foreach=False)
    ema=ShardEMA(model)
    loss=model(torch.zeros(1,device='cuda')).float()*(rank+1);loss.backward();model.reshard()
    norm=model.clip_grad_norm_(1.,foreach=False)
    opt.step();opt.zero_grad();ema.update(model,.9999,0)
    expected={name:local(p).detach().clone() for name,p in model.named_parameters()}
    moments={}
    for leaf in optimizer_parts(opt):
        for p,state in leaf.state.items():
            for key in ('exp_avg','exp_avg_sq'):
                assert state[key].device.type=='cpu' and state[key].dtype==torch.float32
            moments[id(p)]={key:local(state[key]).clone() for key in ('exp_avg','exp_avg_sq')}
    state=OptimizerState(model,opt).state_dict()
    key='state.block.experts.weight.exp_avg'
    assert tuple(state[key].shape)==(4,4,4) and state[key].device.type=='cpu'
    saved_rng=rng_state()
    meta=metadata('fixture',1,{},dict(test='parameter_only'),topology(2),{})
    checkpointer=build_checkpointer('fsdp2','dcp')
    with publication(root/'checkpoint-1',meta) as staged:
        checkpointer.save(str(staged/'fixture'),dict(model=model,optimizer=opt,extra_state=dict(rng=saved_rng,ema=ema.state_dict())))
    _,saved_meta=read_metadata(root/'checkpoint-1')
    check_resume(saved_meta,dict(test='parameter_only'),topology(2),'fixture')
    assert resolve_checkpoint(root/'latest')==root.resolve()/'checkpoint-1'
    with torch.no_grad():
        for p in model.parameters():local(p).zero_()
        for leaf in optimizer_parts(opt):
            for state in leaf.state.values():
                for key in ('exp_avg','exp_avg_sq'):local(state[key]).zero_()
    loaded=checkpointer.load(str(root/'checkpoint-1/fixture'),dict(model=model,optimizer=opt,extra_state={}))
    for name,p in model.named_parameters():
        assert p.device.type=='cpu'
        torch.testing.assert_close(local(p),expected[name],rtol=0,atol=0)
    for leaf in optimizer_parts(opt):
        for p,state in leaf.state.items():
            for key in ('exp_avg','exp_avg_sq'):
                assert state[key].device.type=='cpu'
                torch.testing.assert_close(local(state[key]),moments[id(p)][key],rtol=0,atol=0)
    ema=ShardEMA(model,initialize=False)
    ema.load_state_dict(loaded['extra_state']['ema']);restore_rng(loaded['extra_state']['rng'])
    next_loss=model(torch.zeros(1,device='cuda')).float()*(rank+1);next_loss.backward();model.reshard()
    opt.step();opt.zero_grad();ema.update(model,.9999,1)
    torch.save(dict(parameters={name:local(p).detach().cpu() for name,p in model.named_parameters()},
        ema=ema.state_dict()),root/f'rank{rank}_snapshot.pt')
    print(json.dumps(dict(rank=rank,kind='parameter_only_API_fixture',loss=float(loss.detach()),
        resumed_loss=float(next_loss.detach()),grad_norm=float(norm),master_device='cpu',optimizer_device='cpu',
        optimizer_dtype='float32',fused=False,foreach=False,global_expert_moment_shape=[4,4,4])),flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    try:run()
    except Exception:
        import traceback
        traceback.print_exc();os._exit(1)
