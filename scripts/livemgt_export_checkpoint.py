"""Export completed native SFT DCP, independently of the training process."""
import argparse
from livemgt.weights import export_checkpoint


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--assets');p.add_argument('--tokenizer')
    p.add_argument('--which',choices=['student','ema'],default='student')
    p.add_argument('--dtype',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--packed',action='store_true')
    p.add_argument('--legacy-sft',action='store_true',help='Import an old raw SFT DCP with --assets; never marks it formal SFT')
    a=p.parse_args()
    export_checkpoint(a.checkpoint,a.output,which=a.which,dtype='float32' if a.dtype=='fp32' else 'bfloat16',
                      packed=a.packed,assets=a.assets,tokenizer=a.tokenizer,legacy_sft=a.legacy_sft)

if __name__=='__main__':main()
