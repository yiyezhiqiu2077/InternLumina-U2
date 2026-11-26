"""Mask-guided data mode for official SFT; workers consume offline AToken grids."""
import math
import random
import torch
from livemgt.layout import EditRegion, MASK, NEW_LINE
from livemgt.data_io import resolve_path, training_record
from utils.media_layout import add_break_line_multi_codebook, make_special_2d
from utils.media_token_io import load_image_tokens_from_rclone


def process_mask_guided(processor, item):
    from tasks.dataset.xllmx_dataset_sft_multitask_blkpad import _make_user_turn, Turn, _pack_turns
    instruction = training_record(item)
    item = dict(item)
    root = item.get('_live_root', getattr(processor, 'live_data_root', '.'))
    for key in ('source_token_path','target_token_path','mask_path'):
        item[key] = str(resolve_path(item[key], root))
    source,h,w = load_image_tokens_from_rclone(item['source_token_path'])
    target,th,tw = load_image_tokens_from_rclone(item['target_token_path'])
    resolution=getattr(processor,'live_resolution',None)
    if resolution is not None and (h,w)!=(resolution//16,)*2:
        raise ValueError('AToken grid does not match configured SFT resolution')
    if (h,w) != (th,tw):
        raise ValueError('Source and Target token grids must match')
    source,target = torch.as_tensor(source).long(),torch.as_tensor(target).long()
    if min(int(source.min()),int(target.min())) < 0 or max(int(source.max()),int(target.max())) >= 4096:
        raise ValueError('AToken code outside [0,4096)')
    dataset = 'binary' if item.get('mask_encoding') == 'binary_white_edit' else item.get('dataset_name','binary')
    region = EditRegion.load(item['mask_path'],(h,w),item.get('halo',1),dataset)
    if not region.mask.any():
        raise ValueError('empty edit mask is excluded from training')
    if source.shape != (h*w,8) or target.shape != source.shape:
        raise ValueError('AToken files must retain all eight codebooks')
    content = [{'type':'image_url','token':{'token_path':item['source_token_path']}},
               {'type':'text','text':instruction}]
    branch = item.get('condition_branch')
    if branch is None:
        probabilities = getattr(processor,'live_condition_dropout',{})
        draw = random.random()
        branch = 'conditional'
        for name in ('uncond_text','uncond_image','uncond'):
            draw -= probabilities.get(name,0.)
            if draw < 0:
                branch = name
                break
    if branch not in ('conditional','uncond_text','uncond_image','uncond'):
        raise ValueError('unknown condition branch')
    if branch in ('uncond_image','uncond'):
        content = [{'type':'text','text':instruction.replace('<IMG_CONTEXT>','').strip()}]
    if branch in ('uncond_text','uncond'):
        content[-1] = {'type':'text','text':'<uncondition>'}
    system = item.get('system_prompt','Generate an image applying the following editing instruction based on the original image.')
    user = _make_user_turn(processor.tokenizer,system,content,True,0,processor.max_text_length)
    active = region.active.flatten()
    candidates = active.nonzero().flatten().tolist()
    count = max(1,int(len(candidates)*math.cos(random.random()*math.pi/2))) if candidates else 0
    corrupted = torch.tensor(random.sample(candidates,count),dtype=torch.long)
    clean = source.clone()
    clean[active] = target[active]
    noisy = clean.clone()
    labels = torch.full_like(target,-100)
    noisy[corrupted] = MASK
    labels[corrupted] = target[corrupted]
    def suffix(grid, special):
        def boundary(token):
            return make_special_2d(token,'cpu') if special else torch.full((1,8),-100)
        return torch.cat([boundary(157165),boundary(157167),
            add_break_line_multi_codebook(grid,h,w,new_number=NEW_LINE if special else -100),
            boundary(157168),boundary(157166)])
    noisy,clean,labels = suffix(noisy,True),suffix(clean,True),suffix(labels,False)
    types = torch.ones(len(noisy),dtype=torch.long)
    types[2:-2] = 4
    answer = Turn(noisy,clean,labels,types,torch.zeros_like(types),1,True,False)
    data = _pack_turns([user,answer],'mask_guided_edit')[0]
    p = len(user.clean_tokens)
    indices = torch.cat((torch.arange(p),p+region.suffix_indices(item.get('sparse_target',True))))
    total = len(data['input_ids'])
    data = {k:v[indices] if isinstance(v,torch.Tensor) and v.ndim and len(v)==total else v
            for k,v in data.items()}
    data['all_len'] = len(indices)
    rh = torch.zeros(len(indices),dtype=torch.long)
    rw = torch.zeros_like(rh)
    active_suffix = torch.zeros(len(noisy),dtype=torch.bool)
    active_suffix[2:-2].reshape(h,w+1)[:,:w] = region.active
    spatial = torch.cat((torch.zeros(p,dtype=torch.bool),active_suffix))[indices]
    rh[spatial],rw[spatial] = region.bbox
    data['region_height'],data['region_width'] = rh,rw
    if processor.max_len is not None and len(indices)>processor.max_len:
        raise ValueError('mask-guided sample exceeds max_len')
    return (data,)


def estimate_length(processor,item):
    h,w = item.get('grid_hw',(0,0))
    if not h or not w:
        _,h,w = load_image_tokens_from_rclone(str(resolve_path(item['source_token_path'],getattr(processor,'live_data_root','.'))))
    return 2*h*(w+1)+min(len(item['instruction'])*2,processor.max_text_length)+512
