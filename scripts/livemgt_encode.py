"""Offline AToken image encoding, using the same pixel normalization as U2."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image

def encode_image(wrapper,path,resolution=512):
    image=Image.open(path).convert('RGB').resize((resolution,resolution),Image.Resampling.LANCZOS)
    pixels=torch.from_numpy(np.array(image)).cuda().float()/255*2-1
    with torch.inference_mode():
        tokens,coords=wrapper.extract_encode(wrapper.image_video_to_sparse_tensor([pixels]))
    return image,tokens.long(),coords.long()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--images',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--atoken',required=True)
    parser.add_argument('--resolution',type=int,default=512)
    args=parser.parse_args()
    from atoken_inference.atoken_wrapper import ATokenWrapper
    wrapper=ATokenWrapper('atoken_inference/configs/atoken-sod.yaml',args.atoken).cuda().bfloat16().eval().requires_grad_(False)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for path in args.images:
        _,tokens,coords=encode_image(wrapper,path,args.resolution)
        torch.save({'indices':tokens.cpu(),'coords':coords.cpu()},output/(Path(path).stem+'.pt'))

if __name__=='__main__':main()
