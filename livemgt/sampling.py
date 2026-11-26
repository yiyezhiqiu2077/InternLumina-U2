"""Reproducible rank/worker shards, per-source epoch shuffles and mixture draws.

The sampler design follows Lumina-DiMOO livemgt_training/full/data.py.
VeOmni still owns SFT dynamic packing and StatefulDataLoader buffering.
"""
import hashlib
import json
from pathlib import Path
import random
import yaml
from livemgt.data_io import training_record


def records_from_manifest(path, root=None):
    path = Path(path).resolve()
    if path.suffix in ('.yaml', '.yml'):
        spec = yaml.safe_load(path.read_text())
        rows = []
        for entry in spec['META']:
            child = Path(entry['path'])
            if not child.is_absolute(): child = path.parent/child
            rows.extend(records_from_manifest(child, root))
        return rows
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        training_record(row)
        base = Path(root).resolve() if root else path.parent
        # Relative paths remain in the manifest for identity; resolution is local.
        row = dict(row, _live_root=str(base))
        rows.append(row)
    if not rows: raise ValueError(f'Empty training manifest: {path}')
    return rows


class ShuffledSampler:
    def __init__(self, rows, mode='manifest', mixture=None, seed=42, rank=0, world=1):
        if mode not in ('manifest','mixture'): raise ValueError('Expected manifest or mixture mode')
        self.rows, self.seed, self.rank, self.world = rows, seed, rank, world
        pools = {}
        if mode == 'mixture':
            for i, row in enumerate(rows):
                name = row.get('dataset_name', row.get('dataset', '')).lower().replace('-', '')
                pools.setdefault(name, []).append(i)
            weights = mixture or dict(interedit=.9, magicbrush=.05, maskedit=.05)
            if set(weights)-set(pools) or any(v<=0 for v in weights.values()) or abs(sum(weights.values())-1)>1e-8:
                raise ValueError('Mixture weights must name present sources, be positive and sum to one')
            pools = {key:pools[key] for key in sorted(weights)}
        else:
            pools, weights = {'manifest':list(range(len(rows)))}, {'manifest':1.}
        if any(len(pool)<world for pool in pools.values()):
            raise ValueError('Each sampled source must contain at least one distinct record per rank/worker shard')
        self.pools = {key:pool[rank::world] for key,pool in pools.items()}
        self.keys = list(self.pools)
        self.weights = [weights[key] for key in self.keys]
        self.cursor = 0
        self.counts = {key:0 for key in self.keys}
        self.dataset_counts = {}
        self.orders = {}
        self.identity = hashlib.sha256(json.dumps(dict(seed=seed,mode=mode,weights=weights,
            records=[{k:v for k,v in row.items() if k!='_live_root'} for row in rows]),sort_keys=True).encode()).hexdigest()

    def next(self):
        key = random.Random(self.seed+104729+1000003*self.rank+self.cursor).choices(self.keys,self.weights)[0]
        count = self.counts[key]
        pool = self.pools[key]
        epoch, index = divmod(count,len(pool))
        if key not in self.orders or self.orders[key][0] != epoch:
            order = list(range(len(pool)))
            key_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little')
            random.Random(self.seed+key_seed+1000003*self.rank+epoch).shuffle(order)
            self.orders[key] = epoch, order
        row = self.rows[pool[self.orders[key][1][index]]]
        self.cursor += 1
        self.counts[key] += 1
        dataset = row.get('dataset_name',row.get('dataset','unknown'))
        self.dataset_counts[dataset] = self.dataset_counts.get(dataset,0)+1
        return row

    def state_dict(self):
        return dict(version=1,identity=self.identity,rank=self.rank,world=self.world,cursor=self.cursor,
                    source_counts=dict(self.counts),dataset_counts=dict(self.dataset_counts))

    def load_state_dict(self, state):
        for key,value in dict(version=1,identity=self.identity,rank=self.rank,world=self.world).items():
            if state.get(key)!=value:raise ValueError(f'Sampler {key} differs; use weight initialization for topology/data migration')
        if set(state['source_counts'])!=set(self.counts) or sum(state['source_counts'].values())!=state['cursor']:
            raise ValueError('Invalid sampler source counts')
        self.cursor=state['cursor'];self.counts=dict(state['source_counts'])
        self.dataset_counts=dict(state['dataset_counts']);self.orders.clear()


def manifest_files(path):
    path=Path(path).resolve()
    result=[path]
    if path.suffix in ('.yaml','.yml'):
        for entry in yaml.safe_load(path.read_text())['META']:
            child=Path(entry['path'])
            result.extend(manifest_files(child if child.is_absolute() else path.parent/child))
    return result
