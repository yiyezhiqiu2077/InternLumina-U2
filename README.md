# InternLumina-U2 × LiveMGT

Mask-guided editing and multi-codebook Region-DiMO with InternLumina-U2's
AToken, LLaDA2 MoE Backbone, native hidden-state CFG and eight-codebook AR head.
Sparse targets retain absolute positions and full references. Region-size
conditioning, token-type RoPE C, source token locking and CBC G/W/J are included.
Original [U2 multitask and PHV entrypoints](https://github.com/InternLM/InternLumina-U2) remain available.

## Installation

Create a Python 3.11 environment and install PyTorch 2.6.0 with CUDA 12.4:

```bash
conda create -n internlumina-u2 python=3.11 -y
conda activate internlumina-u2

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install flash-attn==2.7.2.post1 --no-build-isolation
pip install -e VeOmni --no-deps
export PYTHONPATH="$PWD:$PWD/VeOmni"
```

Flash Attention is required primarily by AToken; the U2 Backbone defaults to
PyTorch SDPA. To build Flash Attention, install the CUDA 12.4 Toolkit (including
`nvcc`), a compatible GCC/G++ toolchain, and `ninja`; point `CUDA_HOME` to the
Toolkit installation. The PyTorch wheel alone does not provide the compiler.
Use a Linux environment with an NVIDIA driver and GPU compatible with the
selected CUDA/PyTorch and Flash Attention versions. See the
[PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v260)
and [Flash Attention build requirements](https://github.com/Dao-AILab/flash-attention#installation-and-features).

## Models and AToken

Download [InternLumina-U2](https://huggingface.co/internlm/InternLumina-U2)
and its official AToken weights. Paths below are selected by the user:
`BASE_SPLIT`, `BASE_PACKED`, `ATOKEN`, `DATA`, `SFT_RUN`, and `DIMO_RUN`.
Convert the pretrained split experts to packed training layout:

```bash
python scripts/moe_convertor.py -i "$BASE_SPLIT" -o "$BASE_PACKED" -m merge
```

Training uses FP32 master parameters, FP32 AdamW states and BF16 forwards.
AToken is frozen and offline. Teacher is frozen; Student and Auxiliary use full
fine-tuning. DiMO initialization uses an SFT **FP32 packed master export**;
Teacher may use the matching BF16 SFT export.

## Data preparation

Raw JSONL records use paths relative to the manifest or `--data-root`:

```json
{"dataset_name":"magicbrush","split":"train","source":"source.png","target":"target.png","mask":"mask.png","instruction_en":"Make the cup blue."}
```

MagicBrush RGBA uses inverted alpha. Inter-Edit and MaskEdit use white=edit
masks. Source, Target and Mask share resize/crop geometry. Empty/corrupt records,
non-training splits and Inter-Edit text edits are excluded. Inter-Edit requires
existing English translations. Use `scripts/livemgt_export_data.py --help` for
the original release readers.

```bash
python scripts/livemgt_prepare_data.py --input "$DATA/raw.jsonl" \
  --output "$DATA/encoded" --atoken "$ATOKEN" --data-version release-v1 \
  --resolution 512 --halo 1
```

Encoded records retain all eight codebooks and coordinates. Preparation writes
`dataset_identity.json` with the release version and AToken weight/config
hashes. Existing encodings can supply `--data-version` and
`--atoken-identity '{"weights_sha256":"...","config_sha256":"..."}'` explicitly.
No re-encoding is needed when relocating assets.

Both trainers accept `--data-mode manifest` or `--data-mode mixture`. Mixture
uses Inter-Edit/MagicBrush/MaskEdit probabilities 90/5/5, configured in YAML.
The merged manifest must include all selected sources. Each source must have
at least one record per rank/worker shard. Sampling uses disjoint shards,
per-source epoch shuffles and independent source counts. Sampler/RNG state is
saved with checkpoints. SFT keeps native VeOmni Dataset processing and Dynamic
Packing; its separate `native` data mode retains original U2 multitask YAMLs.

## SFT

```bash
./train_livemgt.sh --model "$BASE_PACKED" --data "$DATA/encoded/train.jsonl" \
  --data-root "$DATA/encoded" --output "$SFT_RUN"
```

Defaults: 512 resolution, halo 1, FSDP2, full fine-tuning, LR 1e-6, AdamW
betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, 100 update warmup,
constant LR, gradient checkpointing, max gradient norm 1, micro batch 1,
gradient accumulation 8, CPU FP32 sharded EMA 0.9999 with warmup, and
8,000 optimizer updates. MoE balance weight is 0.001. Conditional dropout
probabilities are configured in `configs/sft_livemgt.yaml`. `--updates` can
explicitly select a different budget. Formal Teacher provenance requires that
configured budget to be completed with the recorded SFT and AToken identities.

Normal checkpoint saves do not export HF weights. Export independently:

```bash
python scripts/livemgt_export_checkpoint.py --checkpoint "$SFT_RUN/checkpoints" \
  --output "$SFT_RUN/master_packed" --dtype fp32 --packed
python scripts/livemgt_export_checkpoint.py --checkpoint "$SFT_RUN/checkpoints" \
  --output "$SFT_RUN/teacher_packed" --dtype bf16 --packed
python scripts/livemgt_export_checkpoint.py --checkpoint "$SFT_RUN/checkpoints" \
  --output "$SFT_RUN/inference_split" --dtype bf16
```

`--assets` and `--tokenizer` select relocated assets. `--which ema` exports the
sharded SFT EMA as BF16. Explicit `--legacy-sft --assets ...` can import an old
raw SFT DCP as model weights; it does not attest formal SFT provenance.

## Region-DiMO

```bash
./train_dimo.sh --teacher "$SFT_RUN/teacher_packed" \
  --model "$SFT_RUN/master_packed" --data "$DATA/encoded/train.jsonl" \
  --data-root "$DATA/encoded" --output "$DIMO_RUN"
```

Defaults are 4,000 Student updates, one Auxiliary round, independent AdamW and
schedulers, all-R Student masking, CBC G/W/J enabled, GT CE on M with weight
0.1, Auxiliary CE on Q with label smoothing 0.1, and GAN disabled.
Student/Auxiliary are conditional-only. Teacher ordinary/Dual CFG coefficients
are configured in YAML and operate on Backbone hidden states. PHV is off.
FKL and GT CE share gradient-enabled Student Backbone states with separate
sampled/GT codebook histories. Auxiliary samples are generated after the Student
update. Formal initialization checks SFT lineage, AToken identity and FP32 master
precision. Master, BF16 Teacher and EMA exports retain the source checkpoint
ID; formal initialization requires the same actual SFT checkpoint for all
three roles. Older checkpoints derive this identity from native DCP contents.
`--allow-development-weights` explicitly permits temporary SFT
weights for bounded development runs.

```bash
python scripts/export_dimo.py --checkpoint "$DIMO_RUN" --which student \
  --output "$DIMO_RUN/student_split"
python scripts/export_dimo.py --checkpoint "$DIMO_RUN" --which ema \
  --output "$DIMO_RUN/ema_split"
```

## Multi-step and one-step inference

```bash
python infer_livemgt.py --checkpoint "$SFT_RUN/inference_split" --atoken "$ATOKEN" \
  --source source.png --mask mask.png --instruction 'Make the cup blue.' \
  --output result_sft
python infer_dimo.py --checkpoint "$DIMO_RUN/ema_split" --atoken "$ATOKEN" \
  --source source.png --mask mask.png --instruction 'Make the cup blue.' \
  --output result_dimo --ar-kv-cache
```

SFT defaults to 18 MaskGit steps; DiMO uses one sparse spatial Backbone forward
followed by the native sequential eight-codebook AR head. Both default to BF16,
512 resolution and halo 1; `--dtype fp32` is available. `--source-tokens` accepts
aligned offline indices/coordinates. `--mask-dataset magicbrush` decodes raw RGBA
masks. SFT supports native Dual CFG with `--cfg 0 --cfg-text ... --cfg-img ...`,
independent immutable prefix caches and `--no-condition-cache`.

## Milestone editing

Export the selected checkpoint once with the commands above, then evaluate a
small fixed JSONL case list using an exported BF16 split checkpoint:

```json
{"source":"source.png","mask":"mask.png","instruction":"Make the cup blue.","mask_dataset":"binary"}
```

Paths are relative to the case manifest; `source_tokens` can replace `source`.

```bash
python scripts/livemgt_eval.py --phase sft --checkpoint "$SFT_RUN/inference_split" \
  --atoken "$ATOKEN" --cases cases.jsonl --output eval_sft
python scripts/livemgt_eval.py --phase dimo --checkpoint "$DIMO_RUN/ema_split" \
  --atoken "$ATOKEN" --cases cases.jsonl --output eval_dimo
```

The independent runner loads U2, the text tokenizer and AToken once, then runs
cases sequentially with fresh random state, CFG branches and prefix caches.
Defaults are SFT 18 steps or DiMO one step, seed 42, 512 resolution and halo 1.
Each JSONL row can override `seed` and inference options such as `temperature`
and, for SFT, `steps`, `cfg`, `cfg_text`, `cfg_img` and `condition_cache`.
Each case saves images, tokens, settings and sampling time; `loading.json`
records model loading separately. Evaluation does not export weights or run
inside the training loop.

## Distributed execution and checkpoints

Both launchers automatically use visible GPUs. Common options are `--gpus`,
`--global-batch`, `--micro-batch`, `--grad-accum`, `--ep`, `--execution-mode`,
`--data`, `--data-root`, `--output`, `--resume`, and `--updates`. Environment
alternatives include `LIVEMGT_GPUS`, `NPROC_PER_NODE`, `GLOBAL_BATCH_SIZE`,
`GRADIENT_ACCUMULATION`, `MODEL_INIT_PATH`, `TEACHER_PATH`, `TOKENIZER_PATH`,
`TRAIN_MANIFEST`, `DATA_ROOT`, `OUTPUT_DIR`, and `RESUME_CKPT`.
For multiple nodes, set `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT`;
model/data/checkpoint paths must be accessible to all ranks.

Automatic global batch is DP ranks × micro batch × accumulation. SFT measures
packed token microbudgets, not a fixed number of source examples; native packing
and token-weighted loss reduction remain intact. Learning rates do not scale
with GPU count.

`--execution-mode gpu` uses GPU-resident FSDP2. Explicit
`--execution-mode cpu_offload` uses native CPU parameter/gradient shards and
CPU FP32 AdamW updates with fused=false, foreach=false. DiMO Teacher, Student,
Auxiliary and EMA are offloaded in this mode. CPU/memory and checkpoint disk
lower bounds are checked before allocating full state. Idle optimizer offload
is a separate GPU-mode option; it is disabled for CPU-resident optimizers.

```bash
./train_livemgt.sh --model "$BASE_PACKED" --data "$DATA/encoded/train.jsonl" \
  --output "$SFT_RUN" --resume auto
./train_dimo.sh --teacher "$SFT_RUN/teacher_packed" \
  --model "$SFT_RUN/master_packed" --data "$DATA/encoded/train.jsonl" \
  --output "$DIMO_RUN" --resume auto
```

Native DCP stores model/optimizer states, schedulers, local EMA, Python/CPU/CUDA
RNG, data sampling/packing state, update count and full configuration. Checkpoints
are staged then atomically published with `COMPLETE`, `latest`, and `latest.json`.
Defaults retain the latest two complete checkpoints plus configured milestones
and final checkpoints, at intervals of 500 updates. With keep=2, reserve capacity
for three full checkpoints during atomic staging. Protected checkpoints outside
the latest two add their own size to that peak. Startup logs show this capacity
estimate; a save still requires free space for the new checkpoint and only
prunes old checkpoints after successful publication. Exact resume requires the
same world size, EP, mesh and worker topology and matching training semantics.
For other topologies, initialize from exported model weights. Cross-server paths
may change while content identities remain fixed.

## Licenses and sources

InternLumina-U2 and bundled VeOmni retain their [Apache 2.0 license](LICENSE).
AToken retains its [original license](atoken_inference/LICENSE).
CBC geometry/sampling derives from [LiveMGT](https://github.com/Shi-qingyu/EditMGT)
under [CC-BY-4.0](licenses/EditMGT-LICENSE). Training/data/checkpoint design also
references [Lumina-DiMOO](https://github.com/yiyezhiqiu2077/Lumina-DiMOO).
