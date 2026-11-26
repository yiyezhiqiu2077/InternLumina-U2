"""CPU sampler replay and actual VeOmni dynamic-packing continuation."""
import argparse
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer
from livemgt.sampling import ShuffledSampler
from livemgt.sft_data import EditingDataset
from tasks.dataset.xllmx_dataset_sft_multitask_blkpad import ItemProcessorBlkPad
from veomni.data.data_collator import CollatePipeline, DataCollatorWithPacking
import veomni.data.data_loader as loader


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True);parser.add_argument('--tokenizer',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    source=Path(args.manifest).resolve()
    folder=Path(args.output);folder.mkdir(parents=True,exist_ok=True)
    actual=[json.loads(line) for line in source.read_text().splitlines()]
    rows=[]
    for row in actual:
        for i in range(16):rows.append(dict(row,sample_uid=row['dataset_name']+str(i)))
    manifest=folder/'train.jsonl';manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    config=dict(mode='mixture',mixture=dict(interedit=.9,magicbrush=.05,maskedit=.05),seed=42)
    sampler=ShuffledSampler(rows,rank=0,world=4,**config)
    for _ in range(37):sampler.next()
    state=sampler.state_dict();expected_uids=[sampler.next()['sample_uid'] for _ in range(20)]
    restored=ShuffledSampler(rows,rank=0,world=4,**config);restored.load_state_dict(state)
    assert [restored.next()['sample_uid'] for _ in range(20)]==expected_uids
    loader.get_parallel_state=lambda:SimpleNamespace(dp_size=1,dp_rank=0,sp_size=1,sp_enabled=False)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,trust_remote_code=True)
    def build(workers):
        processor=ItemProcessorBlkPad(tokenizer,4096)
        dataset=EditingDataset(manifest,processor,root=str(source.parent),**config)
        return loader.build_dataloader(dataset,1,2,1,4096,8,num_workers=workers,pin_memory=False,
            dyn_bsz_buffer_size=4,collate_fn=CollatePipeline([DataCollatorWithPacking()]))
    observations=[]
    for workers in (0,2):
        random.seed(42);torch.manual_seed(42)
        data=build(workers);iterator=iter(data);next(iterator)
        saved=copy.deepcopy(data.state_dict())
        python=random.getstate();cpu=torch.get_rng_state()
        expected=next(iterator)
        resumed=build(workers);resumed.load_state_dict(saved)
        random.setstate(python);torch.set_rng_state(cpu)
        actual=next(iter(resumed))
        for a,b in zip(expected,actual):
            for key in ('input_ids','labels','position_ids','type_position_ids','region_height','region_width'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        observations.append(dict(workers=workers,microbatches=len(actual),packed_lengths=[len(b['input_ids']) for b in actual],
                                 saved_completed_batches=saved['step']))
    print(json.dumps(dict(source_counts=state['dataset_counts'],replay_uids=expected_uids,
                         packing=observations)),flush=True)

if __name__=='__main__':main()
