"""Focused packed/split serialization and new-parameter round trip."""
import json
import tempfile
from pathlib import Path
import torch
from models.internluminau2.configuration_internluminau2 import LLaDA2MoeConfig
from scripts.moe_convertor import moe_merge,split_moe_experts
from livemgt.export import export_assets


def main():
    config=LLaDA2MoeConfig(num_hidden_layers=1,first_k_dense_replace=0,num_experts=2)
    with tempfile.TemporaryDirectory() as directory:
        for kind in ('llada2_moe','llada2_moe_veomni'):
            config.model_type=kind;config.save_pretrained(directory)
            assert json.loads((Path(directory)/'config.json').read_text())['model_type']==kind
            export_assets(directory,model_type=kind)
    state={}
    for e in range(2):
        for proj in ('gate_proj','up_proj','down_proj'):
            state[f'model.layers.0.mlp.experts.{e}.{proj}.weight']=torch.randn(4,4)
    state['model.rotary_emb.type_phase']=torch.randn(3,32)
    state['model.region_conditioning.mlp.2.weight']=torch.randn(8,4)
    packed=moe_merge(dict(state),config)
    restored=split_moe_experts(packed,config)
    assert set(state)==set(restored)
    assert all(torch.equal(v,restored[k]) for k,v in state.items())
    print('Packed/split config identity and region/type-phase conversion round trip exercised.')

if __name__=='__main__':main()
