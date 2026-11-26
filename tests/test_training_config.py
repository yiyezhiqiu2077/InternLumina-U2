"""CPU checks for effective optimizer-update defaults and portable launch resolution."""
import argparse
import json
import os
from pathlib import Path
import sys
import yaml
from livemgt.launch import main


def run():
    parser=argparse.ArgumentParser()
    for key in ('model','manifest','output'):parser.add_argument('--'+key,required=True)
    a=parser.parse_args();root=Path.cwd();output=Path(a.output)
    sys.argv=['train_livemgt.sh','--model',a.model,'--data',a.manifest,'--output',str(output)]
    command=[]
    original=os.execv
    os.execv=lambda executable,args:command.extend(args)
    try:main('sft')
    finally:os.execv=original
    config=yaml.safe_load((output/'launch_node0.yaml').read_text())
    for key in ('RANK','LOCAL_RANK'):os.environ[key]='0'
    local=int(command[command.index('--nproc_per_node')+1])
    world=local*int(command[command.index('--nnodes')+1])
    os.environ['WORLD_SIZE']=str(world);os.environ['LOCAL_WORLD_SIZE']=str(local)
    from tasks.train_sft import Arguments
    from veomni.utils.arguments import parse_args
    sys.argv=['train_sft.py',str(output/'launch_node0.yaml')]
    args=parse_args(Arguments)
    args.train.compute_train_steps(4096,10**11,None)
    assert args.train.global_batch_size==world*8 and args.train.gradient_accumulation_steps==8
    assert args.train.train_steps==8000 and args.train.lr==1e-6 and args.train.warmup_updates==100
    assert args.train.ema_warmup and not args.train.save_hf_weights
    dimo=yaml.safe_load((root/'configs/dimo_livemgt.yaml').read_text())
    assert dimo['train']['updates']==4000 and dimo['train']['auxiliary_rounds']==1
    print(json.dumps(dict(global_batch=args.train.global_batch_size,accumulation=args.train.gradient_accumulation_steps,
        max_updates=args.train.train_steps,lr=args.train.lr,warmup_updates=args.train.warmup_updates,
        automatic_hf_export=args.train.save_hf_weights,batch_units='packed token microbudgets')))

if __name__=='__main__':run()
