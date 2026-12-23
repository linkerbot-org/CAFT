# Checkpoint format

## CAFT encoder

The encoder checkpoint contains the shared spatial CNN and causal temporal Transformer weights for the 9-frame, two-pad force interface. The fixed coordinate grid is stored as the `coordinate_grid` tensor.

## FTP-1 + CAFT task checkpoints

Each task checkpoint contains:

```text
<task>/
  model.safetensors
  model_config.json
  tactile_input_config_file.json
  task.json
  hpt_tokenizer/
  normalization/
    coordinate_grid.npy
```

The checkpoint uses a relative path for `normalization/coordinate_grid.npy`, so the directory can be moved or loaded directly from a local download.
`task.json` records the domain, prompt, `action_joint_rep`, tactile shape, and
the nine tactile-history frame offsets used by the checkpoint.

To export a training checkpoint:

```bash
uv run python scripts/prepare_checkpoint.py \
  --source runs/ftp1/insert_hole-caft/19999 \
  --task insert_hole \
  --caft-encoder checkpoints/caft-encoder/caft_encoder.safetensors \
  --output checkpoints/exported/insert_hole
```
