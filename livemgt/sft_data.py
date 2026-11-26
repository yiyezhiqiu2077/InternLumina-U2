"""Shuffled manifest/mixture records processed by official U2 SFT + VeOmni packing."""
import random
import torch
from torch.utils.data import IterableDataset, get_worker_info
from livemgt.sampling import ShuffledSampler, records_from_manifest


class EditingDataset(IterableDataset):
    def __init__(self, manifest, processor, *, root=None, mode='manifest', mixture=None,
                 seed=42, rank=0, world=1, halo=1, resolution=512):
        self.rows=records_from_manifest(manifest,root)
        self.processor=processor
        self.settings=dict(mode=mode,mixture=mixture,seed=seed)
        self.rank,self.world,self.halo=rank,world,halo
        self.processor.live_resolution=resolution
        self.sampler=None
        self.saved=None

    def __iter__(self):
        worker=get_worker_info()
        count=worker.num_workers if worker else 1
        index=worker.id if worker else 0
        if self.sampler is None:
            self.sampler=ShuffledSampler(self.rows,rank=self.rank*count+index,world=self.world*count,**self.settings)
        if self.saved is not None:
            self.sampler.load_state_dict(self.saved['sampler'])
            random.setstate(self.saved['python_rng']);torch.set_rng_state(self.saved['torch_rng'])
            self.saved=None
        while True:
            row=dict(self.sampler.next(),halo=self.halo)
            yield self.processor.process_item(row,training_mode=True)

    def state_dict(self):
        if self.sampler is None:return self.saved
        return dict(sampler=self.sampler.state_dict(),python_rng=random.getstate(),torch_rng=torch.get_rng_state())

    def load_state_dict(self,state):
        self.saved=state
