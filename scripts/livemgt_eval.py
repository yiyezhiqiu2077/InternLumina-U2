"""Sequential milestone editing with one shared set of inference models."""
import argparse
import json
from pathlib import Path

import torch

from livemgt.inference import InferenceSession, add_inference_options, run_case, validate_case


def load_cases(manifest, defaults):
    manifest = Path(manifest).resolve()
    common = {'seed', 'resolution', 'halo', 'crop', 'temperature', 'ar_kv_cache', 'mask_dataset'}
    options = common | ({'steps', 'cfg', 'cfg_text', 'cfg_img', 'condition_cache', 'sparse', 'cfg_batch'}
                        if defaults.phase == 'sft' else set())
    cases = []
    for index, line in enumerate(manifest.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get('mask') or not row.get('instruction'):
            raise ValueError('Each case needs a mask and instruction')
        config = dict(vars(defaults), source=None, source_tokens=None, mask_dataset='binary')
        config.update({key: row[key] for key in options if key in row})
        for key in ('source', 'source_tokens', 'mask'):
            if row.get(key):
                path = Path(row[key]).expanduser()
                config[key] = str(path if path.is_absolute() else manifest.parent / path)
        config['instruction'] = row['instruction']
        config['output'] = str(Path(defaults.output).resolve() / f'{index:03d}')
        args = argparse.Namespace(**config)
        validate_case(args, defaults.phase)
        cases.append(args)
    if not cases:
        raise ValueError('Empty editing case manifest')
    return cases


def evaluate(args):
    cases = load_cases(args.cases, args)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    session = InferenceSession.load(args.checkpoint, args.atoken, args.dtype,
        moe_backend=getattr(args, 'moe_backend', 'auto'), expert_layout=getattr(args, 'expert_layout', 'auto'),
        cfg_batch=getattr(args, 'cfg_batch', True))
    (out / 'loading.json').write_text(json.dumps(session.loading_seconds, indent=2) + '\n')
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    for case in cases:
        metrics = run_case(session, case, args.phase)
        print(json.dumps(dict(case=case.output, seed=case.seed, **metrics)), flush=True)


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--phase', choices=['sft', 'dimo'])
    selected, _ = selector.parse_known_args()
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['sft', 'dimo'], required=True)
    add_inference_options(parser, selected.phase)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--output', required=True)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
