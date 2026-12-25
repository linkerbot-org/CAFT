# CAFT

**CAFT: Unified Tactile Encoding with Contact-Anchored Force over Time**

This repository provides CAFT post-training, inference, and dataset utilities for FTP-1 on UniVTAC.

Project page: https://linkerbot-org.github.io/CAFT/

Paper: https://arxiv.org/abs/2612.36765

## Authors

Yan Yang*, Tongyu Wei*, Siyuan Zhang, Xuetao Xing†, Huaxia Xia

\* Equal contribution. † Corresponding author: xuetao@linkerbot.cn

Affiliation: Linkerbot (Beijing) Technology Co., Ltd., China

## Installation

```bash
git clone https://github.com/linkerbot-org/CAFT.git
cd CAFT
uv sync
TRANSFORMERS_DIR="$(uv run python -c \
  'import pathlib, transformers; print(pathlib.Path(transformers.__file__).resolve().parent)')"
cp -r src/openpi/models_pytorch/transformers_replace/* "$TRANSFORMERS_DIR/"
```

## Models, checkpoints, and dataset

Asset links are also recorded in `configs/assets.json`.

| Asset | Link | Status |
| --- | --- | --- |
| Pretrained CAFT encoder | [linkerbot-org/CAFT-Encoder](https://huggingface.co/linkerbot-org/CAFT-Encoder) | Coming soon |
| Six post-trained task checkpoints | [linkerbot-org/CAFT-FTP1](https://huggingface.co/linkerbot-org/CAFT-FTP1) | Coming soon |
| Six UniVTAC-force datasets | [linkerbot-org/CAFT-UniVTAC](https://huggingface.co/datasets/linkerbot-org/CAFT-UniVTAC) | Coming soon |
| FTP-1 base policy | [MJJJJ1064/ftp1_v0426_50kstep](https://huggingface.co/MJJJJ1064/ftp1_v0426_50kstep) | Available |

The commands below assume the assets have been downloaded to
`checkpoints/caft-encoder`, `checkpoints/caft-ftp1`, and `data`.

The FTP-1 base policy is available now:

```bash
uv run python scripts/download.py \
  --repo MJJJJ1064/ftp1_v0426_50kstep \
  --repo-type model \
  --local-dir checkpoints/ftp1-policy
```

`checkpoints/caft-ftp1/` contains one self-contained directory per task. The
`MJJJJ1064/ftp1_v0426_50kstep` repository is the FTP-1 base policy used to
initialize post-training.

Validate the downloaded assets before running the model:

```bash
uv run python scripts/validate_assets.py \
  --checkpoints-root checkpoints/caft-ftp1 \
  --dataset-root data
```

The dataset layout is documented in [guides/datasets.md](guides/datasets.md), and the checkpoint layout is documented in [guides/checkpoints.md](guides/checkpoints.md).

## Post-training

CAFT post-training starts from an FTP-1 policy checkpoint and initializes the shared tactile encoder from the CAFT encoder checkpoint.

```bash
uv run torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --task insert_hole \
  --data-root data \
  --output-dir runs \
  --base-policy checkpoints/ftp1-policy \
  --caft-encoder checkpoints/caft-encoder/caft_encoder.safetensors
```

Supported tasks:

- `lift_bottle`
- `pull_out_key`
- `lift_can`
- `put_bottle_in_shelf`
- `insert_hole`
- `insert_tube`

If normalization statistics are not bundled with a custom dataset, compute them first:

```bash
uv run python scripts/compute_norm_stats.py \
  --task insert_hole \
  --data-root data \
  --output-dir runs
```

## Checkpoint preparation

Export a final training checkpoint as a self-contained inference checkpoint:

```bash
uv run python scripts/prepare_checkpoint.py \
  --source runs/ftp1/insert_hole-caft/19999 \
  --task insert_hole \
  --caft-encoder checkpoints/caft-encoder/caft_encoder.safetensors \
  --output checkpoints/exported/insert_hole
```

The resulting directory contains `model.safetensors`, `model_config.json`, `task.json`, `hpt_tokenizer/`, `normalization/`, and `tactile_input_config_file.json`.

## Inference

Verify that the checkpoint loads:

```bash
uv run python scripts/infer.py \
  --checkpoint checkpoints/caft-ftp1/insert_hole \
  --domain UniVTACInsertHoleForceV2 \
  --device cuda
```

Run inference from an `.npz` observation:

```bash
uv run python scripts/infer.py \
  --checkpoint checkpoints/caft-ftp1/insert_hole \
  --domain UniVTACInsertHoleForceV2 \
  --input sample.npz \
  --output actions.npy
```

The NPZ arrays use the checkpoint input contract:

- `state`: `(1, 120)` `float32` for the UniVTAC checkpoints;
- `prompt`: scalar string;
- `image__<camera>`: one or more RGB arrays, for example
  `image__camera_ego_rgb_0` with shape `(H, W, 3)`;
- `tactile__right_tactile_gripper`: `(9, 2, 9, 8, 3)` `float32`, without a
  batch dimension.

The tactile axis is ordered oldest to newest. CAFT checkpoints use nine
policy-frame offsets `[-31, -27, -23, -19, -15, -11, -7, -3, 0]`; at episode
start, clamp unavailable offsets to the first available frame. `infer.py`
validates the tactile keys and shapes against `tactile_input_config_file.json`
before running the model.

## UniVTAC evaluation

Use `scripts/eval_univtac.py` from the UniVTAC/Isaac Lab/TacEx environment to
run closed-loop simulation rollouts with the same Isaac Lab and UIPC build used
for the training force data:

```bash
python scripts/eval_univtac.py \
  --task insert_hole \
  --checkpoint checkpoints/caft-ftp1/insert_hole \
  --univtac-root /path/to/UniVTAC \
  --save-root eval_results/insert_hole \
  --episodes 100
```

The complete evaluation protocol is documented in
[guides/evaluation.md](guides/evaluation.md).

## Repository layout

```text
configs/        Task dataset configs, CAFT encoder metadata, and dataset templates
guides/         Dataset, checkpoint, and evaluation documentation
scripts/        Training, inference, evaluation, download, and checkpoint utilities
src/caft/       CAFT configuration and encoder-loading code
src/openpi/     FTP-1/PyTorch runtime
tests/          Configuration checks
```

## Citing

If you use CAFT in your research, please cite our [arXiv paper](https://arxiv.org/abs/2612.36765):

```bibtex
@misc{yang2026caft,
  title         = {{CAFT}: Unified Tactile Encoding with Contact-Anchored Force over Time},
  author        = {Yang, Yan and Wei, Tongyu and Zhang, Siyuan and Xing, Xuetao and Xia, Huaxia},
  year          = {2026},
  eprint        = {2612.36765},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.36765}
}
```

## License

The source code is released under Apache-2.0; see `LICENSE`. Model components
derived from Gemma remain subject to `LICENSE_GEMMA.txt`. UniVTAC-derived data
and simulation interfaces follow the UniVTAC license and attribution in
`NOTICE.md`.
