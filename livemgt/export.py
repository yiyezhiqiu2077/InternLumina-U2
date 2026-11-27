"""Attach the canonical model implementation to HF/MoE exports."""
from pathlib import Path
import shutil
import json


def export_assets(output, model_type=None, dtype="bfloat16"):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]/'models/internluminau2'
    for name in ('modeling_internluminau2.py','configuration_internluminau2.py','tokenbridge.py','parallel_plan.py','dimo.py','inference_backend.py'):
        destination=output/name
        if destination.resolve()!=(source/name).resolve():
            shutil.copyfile(source/name,destination)
    config=output/'config.json'
    if config.exists():
        data=json.loads(config.read_text())
        # Transformers serializes the config class model_type, which can differ
        # from the instance's packed layout. Write the actual identity explicitly.
        if model_type is None:
            index=output/'model.safetensors.index.json'
            if index.exists():
                keys=json.loads(index.read_text())['weight_map']
                packed=any('.mlp.experts.gate_proj' in key and not key.endswith('.weight') for key in keys)
                model_type='llada2_moe_veomni' if packed else 'llada2_moe'
        if model_type is not None:
            data['model_type']=model_type
        data['live_token_type_rope']=data.get('live_token_type_rope',True)
        data['live_region_conditioning']='target_original_bbox_v1'
        data['torch_dtype']=dtype
        data['dtype']=dtype
        data['auto_map']={'AutoConfig':'configuration_internluminau2.LLaDA2MoeConfig',
                          'AutoModel':'modeling_internluminau2.LLaDA2MoeModel',
                          'AutoModelForCausalLM':'modeling_internluminau2.LLaDA2MoeModelLM'}
        config.write_text(json.dumps(data,indent=2)+'\n')
