# UniVTAC evaluation

The evaluation script uses the Isaac Lab, TacEx, and UIPC environment provided
by UniVTAC and the same nine-frame force history used during CAFT training.
Run it with the Python environment in which UniVTAC/Isaac Sim is installed,
while exposing the CAFT checkout on `PYTHONPATH`:

Use the same Isaac Lab and UIPC build that generated the training force data.
If your environment uses a patched UIPC backend, prepend its binary directory
to `PYTHONPATH` and point `ISAACLAB_PATH` to the matching Isaac Lab
installation. Different UIPC backends can change contact forces and success
rates even for the same checkpoint.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONPATH="$PWD:$PWD/src:/path/to/UniVTAC:/path/to/UniVTAC/scripts${PYTHONPATH:+:$PYTHONPATH}"

python scripts/eval_univtac.py \
  --task insert_hole \
  --checkpoint checkpoints/caft-ftp1/insert_hole \
  --univtac-root /path/to/UniVTAC \
  --save-root eval_results/insert_hole \
  --episodes 100
```

The script samples the two gelpad force grids directly from TacEx/UIPC, feeds
`(9, 2, 9, 8, 3)` history to the policy, and writes per-episode results plus
`success_rate.json`.

Defaults follow the CAFT evaluation protocol:

- policy-frame history offsets `[-31, -27, -23, -19, -15, -11, -7, -3, 0]`;
- two physics steps per action at the 120 Hz simulation rate;
- UIPC Newton velocity tolerance `1e-7`;
- temporal chunk ensembling with `chunk_first_n=20` and `ensemble_K=0.01`;
- `action_joint_rep=mix`.

Use `--reference-attachments` when the installed TacEx image cannot discover
the reference gelpad attachment nodes automatically.
