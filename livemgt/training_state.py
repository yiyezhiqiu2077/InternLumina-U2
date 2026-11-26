"""Shared native-DCP publication, lineage and exact-topology resume metadata."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import uuid
import torch
import torch.distributed as dist


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def collective_call(function):
    """Use at a rank-aligned boundary before entering model collectives."""
    error=None;value=None
    try:value=function()
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    errors=[None]*dist.get_world_size()
    dist.all_gather_object(errors,error)
    if any(errors):raise RuntimeError(f'Distributed operation failed: {errors}')
    return value


def collective_next(iterator):
    """End the epoch together; propagate errors or uneven exhaustion together."""
    value=None
    try:
        value=next(iterator)
        status=('ready',None)
    except StopIteration:
        status=('end',None)
    except Exception as exc:
        status=('error',f'{type(exc).__name__}: {exc}')
    statuses=[None]*dist.get_world_size()
    dist.all_gather_object(statuses,status)
    if any(kind=='error' for kind,_ in statuses):
        raise RuntimeError(f'Distributed data loading failed: {statuses}')
    if all(kind=='end' for kind,_ in statuses):
        raise StopIteration
    if any(kind=='end' for kind,_ in statuses):
        raise RuntimeError(f'DataLoader ranks exhausted unevenly: {statuses}')
    return value


def checkpoint_disk_plan(single_bytes, keep=2, protected_bytes=0):
    """Capacity for retained regular checkpoints, protected extras and staging."""
    retained=max(1,keep)
    return dict(single_checkpoint_bytes=single_bytes,regular_retained=retained,
                staging_checkpoints=1,protected_extra_bytes=protected_bytes,
                steady_peak_bytes=(retained+1)*single_bytes+protected_bytes,
                single_checkpoint_gb=round(single_bytes/1e9,2),
                steady_peak_gb=round(((retained+1)*single_bytes+protected_bytes)/1e9,2),
                policy='Keep latest regular checkpoints plus milestones/finals; publish before pruning')


def retained_checkpoint_sizes(directory, kind, origin=None, milestones=()):
    result=[]
    directory=Path(directory)
    if not directory.exists():return result
    for folder in directory.iterdir():
        if folder.is_dir() and (folder/'COMPLETE').is_file():
            saved=json.loads((folder/'metadata.json').read_text())
            if saved['kind']==kind and (origin is None or saved['origin']==origin):
                size=sum(file.stat().st_size for file in folder.rglob('*') if file.is_file())
                protected=saved.get('final',False) or saved.get('milestone',False) or saved['update'] in milestones
                result.append((saved['update'],size,protected))
    return sorted(result,key=lambda item:item[0],reverse=True)


def finite(value, name):
    ok=torch.isfinite(torch.as_tensor(value,device='cuda')).all().int()
    dist.all_reduce(ok,op=dist.ReduceOp.MIN)
    if not bool(ok):raise FloatingPointError(f'Non-finite {name} on at least one rank; update aborted')


def rng_state():
    return dict(python=random.getstate(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']);torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['cuda'])


def topology(ep=1, workers=0):
    from veomni.distributed.parallel_state import get_parallel_state
    ps=get_parallel_state()
    return dict(world=dist.get_world_size(),ep=ep,workers=workers,
                dp_shard=ps.dp_shard_size,dp_replicate=ps.dp_replicate_size,tp=ps.tp_size,pp=ps.pp_size,
                cp=ps.cp_size,ulysses=ps.ulysses_size,mesh=ps.device_mesh.mesh.tolist(),
                mesh_names=list(ps.device_mesh.mesh_dim_names),
                expert_mesh=ps.ep_fsdp_device_mesh.mesh.tolist() if ps.ep_fsdp_device_mesh is not None else None)


def atomic_text(path, value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with tmp.open('w') as file:
        file.write(value);file.flush();os.fsync(file.fileno())
    os.replace(tmp,path)
    descriptor=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def model_identity(path):
    root=Path(path)
    weights=sorted(root.glob('*.safetensors'))
    if not weights:raise ValueError(f'No HF safetensors in {root}')
    files=[root/'config.json',*weights,*sorted(root.glob('*.index.json'))]
    from safetensors import safe_open
    import math
    elements=0
    for file in weights:
        with safe_open(file,framework='pt') as handle:
            elements+=sum(math.prod(handle.get_slice(key).get_shape()) for key in handle.keys())
    identity=dict(files={p.name:digest(p) for p in files},weight_elements=elements)
    provenance=root/'TRAINING_PROVENANCE.json'
    identity['provenance']=json.loads(provenance.read_text()) if provenance.exists() else None
    return identity


def data_identity(manifest, version=None, atoken=None):
    from livemgt.sampling import manifest_files
    files=manifest_files(manifest)
    sidecar=Path(manifest).resolve().parent/'dataset_identity.json'
    side=json.loads(sidecar.read_text()) if sidecar.exists() else {}
    version=version or side.get('version')
    atoken=atoken or side.get('atoken')
    if not version or not atoken:raise ValueError('Set data version and AToken content identity, or prepare dataset_identity.json')
    releases=[]
    for file in files:
        stamp=file.parent/'dataset_identity.json'
        if not stamp.exists():continue
        release=json.loads(stamp.read_text())
        if release.get('atoken')!=atoken:raise ValueError('AToken identity differs between declared data and encoded release')
        if file.suffix=='.jsonl' and release.get('manifest_sha256') and release['manifest_sha256']!=digest(file):
            raise ValueError('Encoded manifest differs from its release identity')
        releases.append(release)
    return dict(manifests=[digest(p) for p in files],version=version,atoken=atoken,releases=releases)



def distributed_origin(models, data, semantics, phase, tokenizer=None):
    """Hash weight bytes once on rank zero; identities contain no server paths."""
    value=[None]
    def compute():
        if dist.get_rank()!=0:return
        cache={}
        identities={}
        for role,path in models.items():
            path=str(Path(path).resolve())
            if path not in cache:cache[path]=model_identity(path)
            identities[role]=cache[path]
        token_files={}
        if tokenizer:
            for file in Path(tokenizer).iterdir():
                if file.is_file() and (file.name.startswith('token') or file.name in ('special_tokens_map.json','vocab.json','merges.txt','added_tokens.json')):
                    token_files[file.name]=digest(file)
        value[0]=dict(phase=phase,models=identities,data=data,semantics=semantics,tokenizer=token_files)
    collective_call(compute)
    dist.broadcast_object_list(value,src=0)
    return value[0]


def resolve_checkpoint(path):
    path=Path(path).expanduser().resolve()
    if path.is_file() and path.name=='latest':return resolve_checkpoint(path.parent/path.read_text().strip())
    if (path/'COMPLETE').is_file():return path
    latest=path/'latest.json'
    if latest.is_file():
        child=path/json.loads(latest.read_text())['checkpoint']
        if (child/'COMPLETE').is_file():return child
    raise ValueError(f'No complete checkpoint at {path}')


def read_metadata(path):
    path=resolve_checkpoint(path)
    meta=json.loads((path/'metadata.json').read_text())
    marker=json.loads((path/'COMPLETE').read_text())
    if (marker.get('version')!=1 or marker.get('update')!=meta['update']
            or marker.get('checkpoint_id')!=meta.get('checkpoint_id')):
        raise ValueError('Checkpoint completion marker differs from metadata')
    return path,meta


def check_resume(meta, origin, layout, kind):
    if meta['version']!=1 or meta['kind']!=kind:raise ValueError('Checkpoint phase/schema differs')
    if meta['topology']!=layout:raise ValueError('Exact resume requires the saved world size, EP, mesh and worker topology')
    if meta['origin']!=origin:raise ValueError('Checkpoint model/data/AToken identity or training semantics differs; initialize from exported weights instead')


@contextlib.contextmanager
def publication(path, metadata, keep=2, milestones=()):
    """The caller writes native DCP into a shared temporary directory."""
    path=Path(path)
    token=[uuid.uuid4().hex if dist.get_rank()==0 else None]
    dist.broadcast_object_list(token,src=0)
    metadata['checkpoint_id']='uuid:'+token[0]
    staged=path.with_name('.'+path.name+'.incomplete-'+token[0])
    def prepare():
        if dist.get_rank()!=0:return
        path.parent.mkdir(parents=True,exist_ok=True)
        single=metadata.get('minimum_dcp_bytes',0)
        complete=retained_checkpoint_sizes(path.parent,metadata['kind'],metadata['origin'],milestones)
        protected=sum(size for _,size,protected in complete[max(1,keep):] if protected)
        plan=checkpoint_disk_plan(single,keep,protected)
        plan['existing_complete_bytes']=sum(size for _,size,_ in complete)
        plan['current_save_peak_bytes']=plan['existing_complete_bytes']+single
        metadata['disk_plan']=plan
        free=shutil.disk_usage(path.parent).free
        if free < single:
            raise RuntimeError(f'Insufficient free disk for the new staged DCP ({single} bytes needed, {free} free); '
                               f'retention peak estimate {plan["steady_peak_bytes"]} bytes. Existing checkpoints are retained')
        staged.mkdir(parents=True,exist_ok=True)
    collective_call(prepare)
    dist.barrier()
    yield staged
    dist.barrier()
    def finish():
        if dist.get_rank()!=0:return
        if path.exists():raise FileExistsError(f'Checkpoint already published: {path}')
        atomic_text(staged/'metadata.json',json.dumps(metadata,indent=2)+'\n')
        atomic_text(staged/'COMPLETE',json.dumps(dict(update=metadata['update'],version=1,checkpoint_id=metadata['checkpoint_id']))+'\n')
        os.replace(staged,path)
        atomic_text(path.parent/'latest.json',json.dumps(dict(checkpoint=path.name,update=metadata['update']))+'\n')
        atomic_text(path.parent/'latest',path.name+'\n')
        complete=[]
        for directory in path.parent.iterdir():
            if directory.is_dir() and (directory/'COMPLETE').is_file():
                m=json.loads((directory/'metadata.json').read_text())
                if m['kind']==metadata['kind'] and m['origin']==metadata['origin']:
                    complete.append((m['update'],directory,m))
        complete.sort(key=lambda row:row[0],reverse=True)
        for update,directory,m in complete[max(1,keep):]:
            if update not in milestones and not m.get('final',False) and not m.get('milestone',False):shutil.rmtree(directory)
    collective_call(finish)
    dist.barrier()


def metadata(kind, update, config, origin, layout, model_config, final=False, milestones=()):
    return dict(version=1,kind=kind,update=update,config=config,origin=origin,topology=layout,
                model_config=model_config,final=final,milestone=update in milestones)


def checkpoint_identity(path, meta):
    if meta.get('checkpoint_id'):
        return meta['checkpoint_id']
    # Old checkpoints lack save-time UUIDs. Hash contents rather than inferring
    # identity from configuration/update or a relocatable filesystem path.
    path=Path(path)
    files=sorted(file for file in path.rglob('*') if file.is_file() and (
        file.suffix=='.distcp' or file.name=='.metadata'
        or file.parent.name=='extra_state' or file in (path/'metadata.json',path/'COMPLETE')))
    if not files:raise ValueError('Cannot identify an empty checkpoint')
    h=hashlib.sha256(b'internlumina-sft-checkpoint-v1\0')
    for file in files:
        h.update(str(file.relative_to(path)).encode()+b'\0')
        h.update(bytes.fromhex(digest(file)))
    return 'sha256:'+h.hexdigest()


def require_sft_checkpoint_match(teacher, master):
    checkpoint_id=teacher.get('checkpoint_id')
    if not checkpoint_id or master.get('checkpoint_id')!=checkpoint_id:
        raise ValueError('Teacher and FP32 Student/Auxiliary must originate from the same actual SFT checkpoint; re-export missing identities')
    if master['updates']!=teacher['updates'] or master['origin']!=teacher['origin']:
        raise ValueError('SFT checkpoint provenance differs')


def provenance(meta, role, dtype):
    target=meta['config'].get('train',{}).get('max_steps')
    atoken=meta['origin'].get('data',{}).get('atoken')
    formal=(meta['kind']=='sft' and isinstance(target,int) and not isinstance(target,bool)
            and target>0 and meta['update']>=target and meta.get('final',False)
            and meta['origin'].get('semantics',{}).get('precision')=='fp32_master_bf16_forward'
            and bool(atoken) and atoken not in ('unrecorded_native_tokens','unrecorded_legacy_tokens')
            and not meta['origin'].get('legacy_unattested',False))
    return dict(version=1,phase=meta['kind'],role=role,updates=meta['update'],
        formal_sft=formal,weight_dtype=dtype,origin=meta['origin'],topology=meta['topology'],
        checkpoint_id=meta.get('checkpoint_id'))
