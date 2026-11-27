# InternLumina-U2 × LiveMGT

Mask-guided editing and multi-codebook Region-DiMO using the original AToken,
MoE Backbone, hidden-state CFG and eight-codebook AR head. Full references,
sparse targets, block-level condition caching, region-size conditioning,
token-type RoPE C and source token locking are supported. Original
[U2 multitask and PHV entrypoints](https://github.com/InternLM/InternLumina-U2) remain available.

## Installation

```bash
conda create -n internlumina-u2 python=3.11 -y
conda activate internlumina-u2
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install flash-attn==2.7.2.post1 --no-build-isolation
pip install -e VeOmni --no-deps
export PYTHONPATH="$PWD:$PWD/VeOmni"
```

Flash Attention is primarily required by AToken; the U2 Backbone uses SDPA.
Building Flash Attention requires a compatible NVIDIA driver, CUDA 12.4 Toolkit
with `nvcc`, GCC/G++, and `ninja`. Set `CUDA_HOME` to the Toolkit installation.

## Models and data

Download [InternLumina-U2](https://huggingface.co/internlm/InternLumina-U2) and its
official AToken weights. Set the paths used below to your own locations.
Training requires packed experts:

```bash
python scripts/moe_convertor.py -i "$BASE_SPLIT" -o "$BASE_PACKED" -m merge
```

Raw training JSONL records use paths relative to the manifest or `--data-root`:

```json
{"dataset_name":"magicbrush","split":"train","source":"source.png","target":"target.png","mask":"mask.png","instruction_en":"Make the cup blue."}
```

MagicBrush uses inverted alpha; Inter-Edit and MaskEdit use white=edit masks.
Source, Target and Mask share resize/crop geometry. Empty/corrupt records,
non-training splits and Inter-Edit text edits are excluded. Inter-Edit requires
English translations. Original dataset readers are in `scripts/livemgt_export_data.py`.

```bash
python scripts/livemgt_prepare_data.py --input "$DATA/raw.jsonl" \
  --output "$DATA/encoded" --atoken "$ATOKEN" --data-version release-v1 \
  --resolution 512 --halo 1
```

Offline encodings retain all eight codebooks, coordinates and dataset/AToken
identities. The original U2 multitask data path remains available.

## Training and export

```bash
./train_livemgt.sh --model "$BASE_PACKED" --data "$DATA/encoded/train.jsonl" \
  --data-root "$DATA/encoded" --output "$SFT_RUN"
```

Defaults: full fine-tuning, VeOmni/FSDP2, FP32 master parameters and AdamW states,
BF16 forwards, frozen AToken, resolution 512, halo 1, LR 1e-6, gradient
accumulation 8, EMA 0.9999, and SFT 8,000 optimizer updates. Configuration and
condition dropout are in `configs/sft_livemgt.yaml`; `--updates` overrides the budget.

Export a completed SFT checkpoint for DiMO initialization and inference:

```bash
python scripts/livemgt_export_checkpoint.py --checkpoint "$SFT_RUN/checkpoints" \
  --output "$SFT_RUN/master_packed" --dtype fp32 --packed
python scripts/livemgt_export_checkpoint.py --checkpoint "$SFT_RUN/checkpoints" \
  --output "$SFT_RUN/teacher_packed" --dtype bf16 --packed
```

```bash
./train_dimo.sh --teacher "$SFT_RUN/teacher_packed" \
  --model "$SFT_RUN/master_packed" --data "$DATA/encoded/train.jsonl" \
  --data-root "$DATA/encoded" --output "$DIMO_RUN"
python scripts/export_dimo.py --checkpoint "$DIMO_RUN" --which ema \
  --output "$DIMO_RUN/ema_split"
```

DiMO defaults: 4,000 Student updates, one Auxiliary round, CBC G/W/J enabled,
GT CE weight 0.1 and GAN disabled. See `configs/dimo_livemgt.yaml`. Teacher,
Student and Auxiliary initialization must share the same completed SFT checkpoint
identity; Student/Auxiliary use its FP32 master export.

Launchers detect visible GPUs. Use `--gpus`, `--global-batch`, `--grad-accum`,
`--ep`, or `--execution-mode cpu_offload` as needed. For multiple nodes, set
`NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`. Resume with `--resume auto`.
Native DCP preserves optimizer, EMA, RNG and data state; exact resume requires
matching world size, EP and worker topology. Saves are atomic and prune only
after success. Keeping two checkpoints requires space for three during staging,
plus any protected milestones. HF export is separate from normal saves.

## Inference

```bash
python infer_livemgt.py --checkpoint "$SFT_RUN/teacher_packed" --atoken "$ATOKEN" \
  --source source.png --mask mask.png --instruction 'Make the cup blue.' --output result_sft
python infer_dimo.py --checkpoint "$DIMO_RUN/ema_split" --atoken "$ATOKEN" \
  --source source.png --mask mask.png --instruction 'Make the cup blue.' --output result_dimo
```

SFT defaults to a 64-step MaskGit budget with native early stopping; DiMO uses
one spatial Backbone forward. Defaults are BF16, resolution 512, halo 1 and AR
head KV caching. SFT also enables sparse targets, condition caching and CFG
batching. Each layer captures prefix K/V during the first joint forward;
subsequent cached forwards compute only target tokens. CFG caches are branch-local.

MoE backend `auto` selects Grouped GEMM for BF16 and Split for FP32. Inference
accepts packed or split checkpoints. BF16 Linear uses native projections with
reduced-precision GEMM reduction disabled; numerical differences between joint
and cached execution remain possible. Use `--dtype fp32`, `--moe-backend`,
`--expert-layout`, `--no-ar-kv-cache`, `--no-cfg-batch`, `--no-condition-cache`
or `--no-sparse` to select alternatives. Approximate ML-Cache, PHV and
Plateau-Halton are disabled in this entrypoint.

Ordinary CFG defaults to `--cfg 1`; Dual CFG uses
`--cfg 0 --cfg-text VALUE --cfg-img VALUE`. `--source-tokens` accepts aligned
offline encodings. Use `--mask-dataset magicbrush` for raw RGBA masks.

For sequential multi-image editing, use JSONL with `source`, `mask`,
`instruction` and optional per-case inference settings. Paths are relative
to the manifest. Models are loaded once; seeds and caches reset per case.

```bash
python scripts/livemgt_eval.py --phase sft --checkpoint "$SFT_RUN/teacher_packed" \
  --atoken "$ATOKEN" --cases cases.jsonl --output edits
```

Use `--phase dimo` with a DiMO checkpoint for one-step editing. Each case saves
images, tokens, settings and timing; model loading time is recorded separately.

## Licenses and sources

InternLumina-U2 and bundled VeOmni retain their [Apache 2.0 license](LICENSE).
AToken retains its [original license](atoken_inference/LICENSE).
CBC derives from [LiveMGT](https://github.com/Shi-qingyu/EditMGT) under
[CC-BY-4.0](licenses/EditMGT-LICENSE). The migration also references
[Lumina-DiMOO](https://github.com/yiyezhiqiu2077/Lumina-DiMOO).
