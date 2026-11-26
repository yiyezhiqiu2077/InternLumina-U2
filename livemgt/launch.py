"""Shared portable launcher; execution modes never change precision or trainability."""
import argparse
import json
import os
from pathlib import Path
import sys
import yaml


def main(phase):
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--config',default=str(root/('configs/sft_livemgt.yaml' if phase=='sft' else 'configs/dimo_livemgt.yaml')))
    p.add_argument('--model','--student',dest='model',default=os.getenv('MODEL_INIT_PATH',os.getenv('STUDENT_PATH')))
    for name,env in (('teacher','TEACHER_PATH'),('auxiliary','AUXILIARY_PATH'),('tokenizer','TOKENIZER_PATH'),
                     ('data','TRAIN_MANIFEST'),('data-root','DATA_ROOT'),('output','OUTPUT_DIR'),('resume','RESUME_CKPT'),
                     ('global-batch','GLOBAL_BATCH_SIZE'),('gpus','LIVEMGT_GPUS'),('data-version','DATA_VERSION')):
        p.add_argument('--'+name,default=os.getenv(env))
    p.add_argument('--micro-batch',type=int,default=os.getenv('MICRO_BATCH_SIZE'))
    p.add_argument('--grad-accum',type=int,default=os.getenv('GRADIENT_ACCUMULATION'))
    p.add_argument('--ep',type=int,default=os.getenv('EXPERT_PARALLEL_SIZE'))
    p.add_argument('--execution-mode',choices=['gpu','cpu_offload'],default=os.getenv('EXECUTION_MODE'))
    p.add_argument('--data-mode',choices=['manifest','mixture']+(['native'] if phase=='sft' else []))
    p.add_argument('--atoken-identity',type=json.loads,default=os.getenv('ATOKEN_IDENTITY'))
    p.add_argument('--updates',type=int)
    p.add_argument('--allow-development-weights',action='store_true')
    a,extra=p.parse_known_args()
    if phase=='dimo' and extra:p.error('Unrecognized arguments: '+' '.join(extra))
    if a.gpus:os.environ['CUDA_VISIBLE_DEVICES']=a.gpus
    import torch
    visible=torch.cuda.device_count();processes=int(os.getenv('NPROC_PER_NODE',visible))
    nodes,rank=int(os.getenv('NNODES',1)),int(os.getenv('NODE_RANK',0))
    if not 1<=processes<=visible:p.error('NPROC_PER_NODE exceeds visible GPUs')
    address=os.getenv('MASTER_ADDR','127.0.0.1')
    if nodes>1 and address in ('127.0.0.1','localhost','0.0.0.0'):p.error('Set a reachable MASTER_ADDR for multiple nodes')
    c=yaml.safe_load(Path(a.config).read_text());m,d,t=c['model'],c['data'],c['train']
    sft=phase=='sft'
    def path(value):return str(Path(value).expanduser().resolve()) if value else value
    if a.model:
        if sft:m['load_model_path']=path(a.model);m['model_path']=path(a.model)
        else:m['student']=path(a.model)
    if a.teacher:m['teacher']=path(a.teacher)
    if a.auxiliary:m['auxiliary']=path(a.auxiliary)
    if a.tokenizer:m['tokenizer_path' if sft else 'tokenizer']=path(a.tokenizer)
    elif sft and a.model:m['tokenizer_path']=path(a.model)
    if a.data:d['train_path' if sft else 'manifest']=path(a.data)
    if a.data_root:d['live_data_root' if sft else 'root']=path(a.data_root)
    if a.data_version:d['data_version' if sft else 'version']=a.data_version
    if a.atoken_identity:d['atoken_identity']=a.atoken_identity
    if a.data_mode:d['live_mode' if sft else 'mode']=a.data_mode
    if a.output:t['output_dir' if sft else 'output']=path(a.output)
    if a.micro_batch is not None:t['micro_batch_size']=a.micro_batch
    if a.grad_accum is not None:t['gradient_accumulation']=a.grad_accum
    if a.updates is not None:t['max_steps' if sft else 'updates']=a.updates
    if a.ep is not None:(t if sft else m)['expert_parallel_size']=a.ep
    if a.execution_mode:
        cpu=a.execution_mode=='cpu_offload'
        if sft:t['cpu_offload']=cpu
        else:m['execution_mode']=a.execution_mode
        t['adamw_fused']=not cpu;t['adamw_foreach']=False
    if a.allow_development_weights and not sft:m['allow_development_weights']=True
    if sft:
        m['config_path']=str(root/'configs/model_configs/internluminau2_packed')
    global_batch=a.global_batch if a.global_batch is not None else t['global_batch_size']
    parallel=1 if not sft else t.get('tensor_parallel_size',1)*t.get('pipeline_parallel_size',1)*t.get('context_parallel_size',1)*t.get('ulysses_parallel_size',1)
    dp=processes*nodes//parallel
    if global_batch in (None,'auto'):
        t['global_batch_size']=dp*t['micro_batch_size']*t['gradient_accumulation']
    else:
        t['global_batch_size']=int(global_batch)
        divisor=dp*t['micro_batch_size']
        if t['global_batch_size']%divisor:p.error('Global batch must be divisible by DP ranks * micro batch')
        t['gradient_accumulation']=t['global_batch_size']//divisor
    if min(t['micro_batch_size'],t['gradient_accumulation'],t['global_batch_size'])<1:
        p.error('Batch sizes and accumulation must be positive')
    ep=(t if sft else m)['expert_parallel_size']
    if ep<1 or processes*nodes%ep:p.error('EP must be a positive divisor of world size')
    for value,label in ((m.get('load_model_path') if sft else m.get('teacher'),'model' if sft else 'teacher'),
                        (d.get('train_path' if sft else 'manifest'),'data'),(t.get('output_dir' if sft else 'output'),'output')):
        if not value:p.error('Set --'+label)
    output=Path(t['output_dir' if sft else 'output']);output.mkdir(parents=True,exist_ok=True)
    resume=a.resume or t.get('load_checkpoint_path' if sft else 'resume')
    if resume:
        if resume in ('auto','latest'):resume=str(output/'checkpoints' if sft else output)
        from livemgt.training_state import resolve_checkpoint
        t['load_checkpoint_path' if sft else 'resume']=str(resolve_checkpoint(resume))
    resolved=output/f'launch_node{rank}.yaml';resolved.write_text(yaml.safe_dump(c,sort_keys=False))
    os.environ['PYTHONPATH']=str(root)+os.pathsep+str(root/'VeOmni')+os.pathsep+os.getenv('PYTHONPATH','')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    command=[sys.executable,'-m','torch.distributed.run','--nproc_per_node',str(processes),'--nnodes',str(nodes),
        '--node_rank',str(rank),'--master_addr',address,'--master_port',os.getenv('MASTER_PORT','29500'),
        str(root/('tasks/train_sft.py' if sft else 'tasks/train_dimo.py')),str(resolved),*extra]
    print(json.dumps(dict(command=command,global_batch=t['global_batch_size'],gradient_accumulation=t['gradient_accumulation'],
        batch_units='packed token microbudgets' if sft else 'editing examples')),flush=True)
    os.chdir(root);os.execv(sys.executable,command)
