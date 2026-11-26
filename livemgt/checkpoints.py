"""Reject mismatched packed/split HF checkpoint identities before loading."""
import json
from pathlib import Path
import re


def validate_layout(path, packed):
    path=Path(path)
    config=json.loads((path/'config.json').read_text())
    expected='llada2_moe_veomni' if packed else 'llada2_moe'
    if config.get('model_type')!=expected:
        raise ValueError(f'{path}: expected model_type={expected}, got {config.get("model_type")}')
    index=path/'model.safetensors.index.json'
    if index.exists():keys=json.loads(index.read_text())['weight_map']
    else:
        from safetensors import safe_open
        with safe_open(str(path/'model.safetensors'),framework='pt') as handle:keys=list(handle.keys())
    stacked=any(re.search(r'\.mlp\.experts\.(gate_proj|up_proj|down_proj)$',key) for key in keys)
    split=any(re.search(r'\.mlp\.experts\.\d+\.',key) for key in keys)
    if stacked==split or stacked!=packed:
        raise ValueError(f'{path}: expert tensors disagree with {expected}')
