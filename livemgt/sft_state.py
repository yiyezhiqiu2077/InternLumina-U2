"""SFT native-DCP state, CPU sharded EMA and lineage; HF export is separate."""
from dataclasses import asdict
from pathlib import Path
from veomni.checkpoint import build_checkpointer
from livemgt.training_state import publication, metadata, topology, rng_state


def save(path, model, optimizer, scheduler, ema, dataloader, meter, step, args, origin, final=False):
    config=asdict(args)
    meta=metadata('sft',step,config,origin,topology(args.train.expert_parallel_size,args.data.num_workers),
                  model.config.to_dict(),final,args.train.checkpoint_milestones)
    meta['minimum_dcp_bytes']=16*origin['models']['base'].get('weight_elements',0)
    extra=dict(global_step=step,lr_scheduler=scheduler.state_dict(),train_dataloader=dataloader.state_dict(),
               environ_meter=meter.state_dict(),rng=rng_state(),ema=ema.state_dict(),data_objective='bd_sft')
    with publication(path,meta,args.train.ckpt_max_keep,args.train.checkpoint_milestones) as staged:
        build_checkpointer('fsdp2','dcp').save(str(staged/'sft'),dict(model=model,optimizer=optimizer,extra_state=extra))
