"""Export completed DiMO Student/EMA DCP to BF16 U2 inference weights."""
import argparse
from livemgt.weights import export_checkpoint

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--which',choices=['student','ema'],default='ema')
    p.add_argument('--assets');p.add_argument('--tokenizer');p.add_argument('--packed',action='store_true')
    a=p.parse_args()
    export_checkpoint(a.checkpoint,a.output,which=a.which,packed=a.packed,assets=a.assets,tokenizer=a.tokenizer)
