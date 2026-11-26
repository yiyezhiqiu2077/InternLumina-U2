"""Full-parameter Region-DiMO with native VeOmni FSDP2 GPU/CPU-offload modes."""
import argparse
import json
import os
from pathlib import Path
import random
import traceback
import torch
import torch.distributed as dist
import yaml
import veomni
from transformers import AutoTokenizer
from veomni.distributed.parallel_state import init_parallel_state
from veomni.models.registry import ModelRegistry
from veomni.optim import build_optimizer
from livemgt.dimo import checkpoint
from livemgt.dimo.data import EditStream
from livemgt.dimo.engine import update
from livemgt.dimo.runtime import build_model, ShardEMA, IdleOptimizer, build_scheduler, resource_budget
from livemgt.training_state import data_identity, distributed_origin, collective_call, require_sft_checkpoint_match


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    m,d,t,o=[config[key] for key in ('model','data','train','dimo')]
    if Path(veomni.__file__).resolve().parent!=Path(__file__).resolve().parents[1]/'VeOmni/veomni':
        raise RuntimeError('Use bundled VeOmni via PYTHONPATH=.:VeOmni')
    if o['initial_mask_ratio']!=1 or o['gan']:raise ValueError('This entry requires all-R masking and GAN=false')
    if (o['teacher_cfg_text'] is None)!=(o['teacher_cfg_image'] is None):raise ValueError('Both Dual CFG coefficients are required')
    if m['execution_mode'] not in ('gpu','cpu_offload'):raise ValueError('Unknown execution mode')
    if m['ema_device']!='cpu':raise ValueError('Formal DiMO EMA uses CPU FP32 local shards')
    cpu_offload=m['execution_mode']=='cpu_offload'
    if cpu_offload and (t['adamw_fused'] or t['adamw_foreach']):
        raise ValueError('CPU offload requires fused=false, foreach=false')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size()
    output=Path(t['output']);output.mkdir(parents=True,exist_ok=True)
    try:
        init_parallel_state(dp_size=world,dp_shard_size=world,dp_mode='fsdp2',ep_size=m['expert_parallel_size'],device_type='cuda')
        ModelRegistry.register_modeling_path('models.internluminau2')
        seed=t['seed']+rank;random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        if t['global_batch_size']!='auto':
            divisor=world*t['micro_batch_size']
            if int(t['global_batch_size'])%divisor:raise ValueError('Global batch must be divisible by world * micro batch')
            t['gradient_accumulation']=int(t['global_batch_size'])//divisor
        if min(t['micro_batch_size'],t['gradient_accumulation'],t['auxiliary_rounds'])<1:raise ValueError('Invalid batch/round settings')
        paths=dict(teacher=m['teacher'],student=m.get('student') or m['teacher'],auxiliary=m.get('auxiliary') or m.get('student') or m['teacher'])
        budget=collective_call(lambda:resource_budget(paths,output,cpu_offload,
            local_ranks=int(os.environ.get('LOCAL_WORLD_SIZE','1')),world=world,checkpoint_keep=t['checkpoint_keep']))
        if rank==0:print(json.dumps(dict(resources=budget)),flush=True)
        identity=collective_call(lambda:data_identity(d['manifest'],d['version'],d['atoken_identity']))
        semantics=dict(model={k:m[k] for k in ('execution_mode','expert_parallel_size','gradient_checkpointing','ema_device')},
            data={k:v for k,v in d.items() if k not in ('manifest','root','version','atoken_identity')},
            train={k:v for k,v in t.items() if k not in ('output','resume','updates','save_every','checkpoint_keep','checkpoint_milestones','snapshot')},dimo=o)
        tokenizer=collective_call(lambda:AutoTokenizer.from_pretrained(m['tokenizer'] or m['teacher'],trust_remote_code=True))
        stream=collective_call(lambda:EditStream(d['manifest'],d['root'],d['resolution'],d['halo'],tokenizer,'cuda',rank,world,
                          mode=d['mode'],mixture=d['mixture'],seed=t['seed']))
        origin=distributed_origin(paths,identity,semantics,'dimo',tokenizer=m['tokenizer'] or m['teacher'])
        if not m['allow_development_weights']:
            prov=origin['models']['teacher']['provenance']
            if not prov or not prov.get('formal_sft'):raise ValueError('Formal DiMO requires completed formal SFT provenance; development weights need an explicit override')
            if prov['origin']['data'].get('atoken') != identity['atoken']:
                raise ValueError('Teacher SFT AToken identity differs from DiMO data')
            from safetensors import safe_open
            for role in ('student','auxiliary'):
                master_prov=origin['models'][role]['provenance']
                if not master_prov or not master_prov.get('formal_sft') or master_prov.get('weight_dtype')!='float32' or master_prov.get('lossy_conversion',False):
                    raise ValueError('Teacher and FP32 Student/Auxiliary must come from the same completed formal SFT checkpoint')
                require_sft_checkpoint_match(prov,master_prov)
                def check_master():
                    files=list(Path(paths[role]).glob('*.safetensors'))
                    for file in files:
                        with safe_open(file,framework='pt') as handle:
                            if 'model.word_embeddings.weight' in handle.keys():
                                if handle.get_slice('model.word_embeddings.weight').get_dtype()!='F32':
                                    raise ValueError('Initialize Student/Auxiliary from SFT FP32 packed master export, not BF16 re-upcasting')
                collective_call(check_master)
        if rank==0:
            (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
            print(json.dumps(dict(world=world,global_batch=world*t['micro_batch_size']*t['gradient_accumulation'],
                execution_mode=m['execution_mode'],precision='FP32 master/Adam states, BF16 forward')),flush=True)
        student=build_model(paths['student'],'student',m)
        auxiliary=build_model(paths['auxiliary'],'auxiliary',m)
        teacher=build_model(paths['teacher'],'teacher',m)
        optimizers=[build_optimizer(model,lr=t[role+'_lr'],betas=tuple(t['betas']),eps=t['epsilon'],
            weight_decay=t['weight_decay'],fused=t['adamw_fused'],foreach=t['adamw_foreach'],optimizer_type='adamw',
            no_decay_modules=['LLaDA2MoeRMSNorm','LayerNorm'],no_decay_params=['bias'])
            for model,role in ((student,'student'),(auxiliary,'auxiliary'))]
        schedulers=[build_scheduler(opt,t['warmup']) for opt in optimizers]
        idle=[IdleOptimizer(opt,m['idle_optimizer_offload']) for opt in optimizers]
        ema=ShardEMA(student,'cpu',initialize=not bool(t['resume']))
        step=0
        if t['resume']:
            step=checkpoint.load(t['resume'],student,auxiliary,optimizers,schedulers,ema,stream,origin,config,idle)
        while step<t['updates']:
            update(student,auxiliary,teacher,stream,optimizers,schedulers,idle,ema,step,config,output)
            step+=1
            if (t['save_every'] and step%t['save_every']==0) or step==t['updates']:
                checkpoint.save(output/f'checkpoint-{step}',student,auxiliary,optimizers,schedulers,ema,step,stream,config,
                                origin,idle,final=step==t['updates'])
        dist.destroy_process_group()
    except Exception:
        error=traceback.format_exc();(output/f'error_rank{rank}.txt').write_text(error);print(error,flush=True)
        # A fatal rank exits promptly so torchrun terminates peers blocked in a
        # model collective, rather than hanging in destroy_process_group().
        os._exit(1)


if __name__=='__main__':main()
