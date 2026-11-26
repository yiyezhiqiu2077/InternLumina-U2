"""Official AToken image decode."""
import torch
from PIL import Image
from infer_t2i_sft import unnormalize


@torch.no_grad()
def decode_image(wrapper, tokens, coords):
    from atoken_inference.model.utils import sparse_to_img_list
    reconstruction = wrapper.extract_decode(tokens.cuda(), coords.cuda())
    image = sparse_to_img_list(reconstruction.cpu(), [4,16,16], task_types=['image'])[0]
    return Image.fromarray(unnormalize(image)[0])
