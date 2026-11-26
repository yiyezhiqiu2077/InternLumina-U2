"""Train-only offline AToken records and immutable sparse R layouts."""
import json
from pathlib import Path
import torch
from livemgt.data_io import training_record, resolve_path
from livemgt.layout import EditRegion
from livemgt.generator import build_branches


class EditStream:
    def __init__(self, manifest, root, resolution, halo, tokenizer, device, rank, world, **sampling):
        from livemgt.sampling import ShuffledSampler, records_from_manifest
        self.records = records_from_manifest(manifest, root)
        self.sampler = ShuffledSampler(self.records, rank=rank, world=world, **sampling)
        self.root = Path(root or Path(manifest).resolve().parent)
        self.resolution, self.halo = resolution, halo
        self.tokenizer, self.device, self.rank, self.world = tokenizer, device, rank, world

    @property
    def cursor(self):
        return self.sampler.cursor

    def state_dict(self):
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)

    def next(self):
        row = self.sampler.next()
        root = row['_live_root']
        instruction = training_record(row)
        def load(key):
            value = torch.load(resolve_path(row[key], root), map_location='cpu', weights_only=True)
            tokens = value.get('indices', value.get('tokens')) if isinstance(value, dict) else value
            if tokens.ndim == 3 and tokens.shape[0] == 1:
                tokens = tokens[0]
            return tokens.long()
        source, target = load('source_token_path'), load('target_token_path')
        grid = tuple(row['grid_hw'])
        if grid != (self.resolution//16,)*2:
            raise ValueError('Manifest grid does not match configured AToken resolution')
        if source.shape != target.shape or source.shape != (grid[0]*grid[1], 8):
            raise ValueError('Expected aligned Source/Target [H*W,8]')
        if (source < 0).any() or (source >= 4096).any() or (target < 0).any() or (target >= 4096).any():
            raise ValueError('Invalid codebook IDs')
        encoding = 'binary' if row.get('mask_encoding') == 'binary_white_edit' else row.get('dataset_name', 'binary')
        region = EditRegion.load(resolve_path(row['mask_path'], root), grid, self.halo, encoding)
        if not region.mask.any():
            raise ValueError('Empty edit mask')
        branches = build_branches(self.tokenizer, source, region, instruction, True, self.device, True)
        # Native ordinary CFG removes both conditions. Null-text is additionally
        # needed for J; retain its full reference even when ordinary CFG is used.
        ordinary = build_branches(self.tokenizer, source, region, instruction, True, self.device, False)[1]
        branches.append(ordinary)
        active = region.active.flatten()
        return dict(source=source.to(self.device), target=target[active].to(self.device), region=region,
                    branches=branches, original=region.mask.flatten()[active].to(self.device),
                    instruction=instruction, uid=row.get('sample_uid', str(self.cursor)))


def with_target(branches, sampled, q):
    result = []
    state = sampled.clone()
    state[q] = 5000
    for branch in branches:
        b = dict(branch)
        b['ids'] = branch['ids'].clone()
        b['ids'][branch['active']] = state
        result.append(b)
    return result
