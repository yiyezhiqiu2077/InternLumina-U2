"""CPU-only native DCP -> packed master or BF16 packed/split HF export."""
import json
from pathlib import Path
import shutil
import torch
from veomni.checkpoint import ckpt_to_state_dict
from veomni.models import save_model_weights
from models.internluminau2 import LLaDA2MoeConfig
from scripts.moe_convertor import split_moe_experts
from livemgt.export import export_assets
from livemgt.training_state import read_metadata, provenance, checkpoint_identity


def export_checkpoint(checkpoint, output, *, which='student', dtype='bfloat16', packed=False, assets=None, tokenizer=None, legacy_sft=False):
    if legacy_sft:
        if assets is None:raise ValueError('Legacy SFT import requires --assets')
        from transformers import AutoConfig
        from livemgt.training_state import digest
        path=Path(checkpoint).resolve()
        rank_state=path/'extra_state/extra_state_rank_0.pt'
        extra=torch.load(rank_state,map_location='cpu',weights_only=False)
        meta=dict(kind='sft',update=extra['global_step'],model_config=AutoConfig.from_pretrained(assets,trust_remote_code=True).to_dict(),
            config=dict(model=dict(tokenizer_path=str(assets))),topology=dict(legacy=True),
            origin=dict(phase='sft',legacy_unattested=True,data=dict(atoken='unrecorded_legacy_tokens'),
                        extra_state_sha256=digest(rank_state)))
        phase='sft'
    else:
        path,meta=read_metadata(checkpoint)
        phase=meta['kind']
    if phase=='sft':meta['checkpoint_id']=checkpoint_identity(path,meta)
    if phase not in ('sft','dimo'):raise ValueError('Only SFT/DiMO checkpoints are inference exports')
    if dtype=='float32' and (phase!='sft' or not packed or which!='student'):
        raise ValueError('FP32 master export requires SFT Student/model and packed layout')
    role_path=path if legacy_sft else path/('sft' if phase=='sft' else 'student')
    model_config=dict(meta['model_config'])
    model_config['model_type']='llada2_moe_veomni'
    config=LLaDA2MoeConfig(**model_config)
    if legacy_sft and which!='student':raise ValueError('Legacy import provides model weights only, not a fabricated EMA')
    if which=='student':
        state=ckpt_to_state_dict(str(role_path),str(output),ckpt_manager='dcp')
    elif which=='ema':
        files=sorted((role_path/'extra_state').glob('extra_state_rank_*.pt'))
        if len(files)!=meta['topology']['world']:raise ValueError('Missing rank-local EMA state')
        first=torch.load(files[0],map_location='cpu',weights_only=False)['ema']
        state={key:torch.empty(layout['shape'],dtype=getattr(torch,dtype)) for key,layout in first['layout'].items()}
        for file in files:
            shard=torch.load(file,map_location='cpu',weights_only=False)['ema']
            for key,tensor in shard['values'].items():
                offsets=shard['layout'][key]['offsets']
                slices=tuple(slice(offset,offset+size) for offset,size in zip(offsets,tensor.shape))
                state[key][slices].copy_(tensor)
            del shard
        state.update(first['buffers'])
    else:raise ValueError(which)
    for key in ('model.rotary_emb.type_phase','model.region_conditioning.mlp.2.weight'):
        if key not in state:raise ValueError('Checkpoint missing spatial parameter '+key)
    if not packed:state=split_moe_experts(state,config)
    config.model_type='llada2_moe_veomni' if packed else 'llada2_moe'
    config.torch_dtype=getattr(torch,dtype)
    output=Path(output);output.mkdir(parents=True,exist_ok=True);config.save_pretrained(output)
    saved=meta['config']['model']
    candidates=[tokenizer,assets,saved.get('tokenizer_path') or saved.get('tokenizer'),
                path.parent.parent/'model_assets',path.parent/'model_assets',saved.get('teacher'),saved.get('load_model_path')]
    asset_root=next((Path(candidate) for candidate in candidates if candidate and Path(candidate,'tokenizer_config.json').is_file()),None)
    if asset_root is None:raise ValueError('Set --tokenizer or --assets to the relocated U2 tokenizer directory')
    for file in asset_root.iterdir():
        if file.is_file() and (file.name.startswith('token') or file.name in ('special_tokens_map.json','vocab.json','merges.txt','added_tokens.json')):
            shutil.copyfile(file,output/file.name)
    save_model_weights(str(output),state,save_dtype=dtype)
    export_assets(output,config.model_type,dtype=dtype)
    (output/'TRAINING_PROVENANCE.json').write_text(json.dumps(provenance(meta,which,dtype),indent=2)+'\n')
