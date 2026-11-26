"""Prepare aligned, train-only image triplets with frozen official AToken."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import torch
from PIL import Image, UnidentifiedImageError
from livemgt.data_io import resolve_path, training_record
from livemgt.masks import decode_mask, align_triplet
from scripts.livemgt_encode import encode_image


class InvalidSample(ValueError):
    """Malformed input data, distinct from encoding and system failures."""


def read_triplet(line, root, resolution, crop):
    try:
        item=json.loads(line)
        instruction=training_record(item)
        dataset=item.get('dataset_name',item.get('dataset','binary')).lower().replace('-','')
        with ExitStack() as stack:
            images=[]
            for key in ('source','target','mask'):
                try:
                    image=stack.enter_context(Image.open(resolve_path(item[key],root)))
                    image.load()
                except (FileNotFoundError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
                    raise InvalidSample(str(exc)) from exc
                except OSError as exc:
                    corrupt=('image file is truncated','truncated file read','broken data stream',
                             'broken png file','not enough image data','unrecognized data stream contents')
                    if exc.errno is not None or not any(text in str(exc).lower() for text in corrupt):raise
                    raise InvalidSample(str(exc)) from exc
                images.append(image)
            decoded=decode_mask(images[2],'binary' if item.get('mask_encoding')=='binary_white_edit' else dataset)
            triplet=align_triplet(images[0],images[1],decoded,resolution,crop)
        if not triplet[2].getbbox():raise InvalidSample('empty mask after aligned crop')
        return item,instruction,dataset,triplet
    except (ValueError,KeyError,TypeError) as exc:
        raise InvalidSample(str(exc)) from exc


def prepare_records(manifest, root, out, wrapper, resolution=512, halo=1, crop='center', encode=encode_image):
    records=[];exclusions=[]
    for index,line in enumerate(Path(manifest).read_text().splitlines()):
        if not line.strip():continue
        try:
            item,instruction,dataset,(source,target,mask)=read_triplet(line,root,resolution,crop)
        except InvalidSample as error:
            exclusions.append(dict(line=index+1,reason=str(error)))
            continue
        # Output I/O and model execution are deliberately outside data filtering.
        folder=Path(out)/str(index);folder.mkdir(exist_ok=True)
        source.save(folder/'source.png');target.save(folder/'target.png');mask.save(folder/'mask.png')
        record=dict(task_type='mask_guided_edit',instruction=instruction,upstream_split='train',
            dataset_name=dataset,mask_encoding='binary_white_edit',mask_path=f'{index}/mask.png',
            halo=halo,sparse_target=True,grid_hw=[resolution//16]*2,
            sample_uid=item.get('sample_uid',str(index)),group_id=item.get('group_id'))
        for key in ('source','target'):
            _,tokens,coords=encode(wrapper,folder/(key+'.png'),resolution)
            torch.save({'indices':tokens.cpu(),'coords':coords.cpu()},folder/(key+'.pt'))
            record[key+'_token_path']=f'{index}/{key}.pt'
        records.append(record)
    return records,exclusions


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--data-root',help='Relative asset root; defaults to manifest directory')
    p.add_argument('--atoken',required=True)
    p.add_argument('--resolution',type=int,default=512);p.add_argument('--halo',type=int,default=1)
    p.add_argument('--data-version',required=True,help='Dataset release/revision identifier')
    p.add_argument('--crop',choices=['center','stretch'],default='center')
    a=p.parse_args();torch.set_num_threads(8)
    if a.halo<0 or a.resolution<16 or a.resolution%16:
        p.error('resolution must be a positive multiple of 16; halo must be nonnegative')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=Path(a.input).resolve();root=Path(a.data_root).resolve() if a.data_root else manifest.parent
    from atoken_inference.atoken_wrapper import ATokenWrapper
    wrapper=ATokenWrapper('atoken_inference/configs/atoken-sod.yaml',a.atoken).cuda().bfloat16().eval().requires_grad_(False)
    records,exclusions=prepare_records(manifest,root,out,wrapper,a.resolution,a.halo,a.crop)
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (out/'train.yaml').write_text('relative_paths: true\nMETA:\n  - path: train.jsonl\n')
    (out/'excluded.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in exclusions))
    (out/'prepare_config.json').write_text(json.dumps(vars(a),indent=2))
    from livemgt.training_state import digest
    identity=dict(version=a.data_version,atoken=dict(weights_sha256=digest(a.atoken),
        config_sha256=digest('atoken_inference/configs/atoken-sod.yaml')),
        manifest_sha256=digest(out/'train.jsonl'),resolution=a.resolution,halo=a.halo)
    (out/'dataset_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    if not records:raise ValueError('No valid training samples remain')
    print(json.dumps(dict(prepared=len(records),excluded=len(exclusions))),flush=True)

if __name__=='__main__':main()
