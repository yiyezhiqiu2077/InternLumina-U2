"""Native VeOmni DCP for both optimizers, plus rank-local EMA and RNG state."""
from pathlib import Path
from veomni.checkpoint import build_checkpointer


def save(path, student, auxiliary, optimizers, schedulers, ema, step, stream, config, origin, idle, final=False):
    from livemgt.training_state import publication, metadata, topology, rng_state
    train=config['train']
    meta=metadata('dimo',step,config,origin,topology(config['model']['expert_parallel_size']),
                  student.config.to_dict(),final,train['checkpoint_milestones'])
    meta['minimum_dcp_bytes']=16*origin['models']['student'].get('weight_elements',0)+12*origin['models']['auxiliary'].get('weight_elements',0)
    checkpointer=build_checkpointer('fsdp2','dcp')
    with publication(path,meta,train['checkpoint_keep'],train['checkpoint_milestones']) as staged:
        extra=dict(step=step,schedulers=[s.state_dict() for s in schedulers],ema=ema.state_dict(),
                   rng=rng_state(),sampler=stream.state_dict())
        # Only one GPU-resident role is restored at a time. Native CPU Adam
        # states remain on CPU; its IdleOptimizer manager is disabled.
        for i,(role,model) in enumerate((('student',student),('auxiliary',auxiliary))):
            idle[i].restore()
            state=dict(model=model,optimizer=optimizers[i])
            if i==0:state['extra_state']=extra
            checkpointer.save(str(staged/role),state)
            idle[i].offload()


def load(path, student, auxiliary, optimizers, schedulers, ema, stream, origin, config, idle):
    from livemgt.training_state import read_metadata, check_resume, topology, restore_rng, collective_call
    path,meta=collective_call(lambda:read_metadata(path))
    check_resume(meta,origin,topology(config['model']['expert_parallel_size']),'dimo')
    checkpointer=build_checkpointer('fsdp2','dcp')
    state=checkpointer.load(str(path/'student'),dict(model=student,optimizer=optimizers[0],extra_state={}))
    extra=state['extra_state']
    idle[0].offload()
    checkpointer.load(str(path/'auxiliary'),dict(model=auxiliary,optimizer=optimizers[1]))
    idle[1].offload()
    ema.load_state_dict(extra['ema'])
    for scheduler,saved in zip(schedulers,extra['schedulers']):scheduler.load_state_dict(saved)
    stream.load_state_dict(extra['sampler']);restore_rng(extra['rng'])
    return extra['step']
