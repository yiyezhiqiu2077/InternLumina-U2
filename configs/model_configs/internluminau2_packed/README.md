# Packed-expert configuration

`model_type: llada2_moe_veomni` selects packed expert parameters:

```text
model.layers.N.mlp.experts.{gate_proj,up_proj,down_proj}
```

Training requires this layout. Convert split checkpoints with
`scripts/moe_convertor.py -m merge`.

LiveMGT inference accepts both packed and split checkpoints. `--moe-backend auto`
selects Grouped GEMM for BF16 and Split for FP32; `--expert-layout auto` adapts
the in-memory layout when needed. Weight layout and inference backend are
selected independently of the training Fused MoE implementation.
