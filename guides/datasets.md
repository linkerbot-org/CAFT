# Dataset format

Each task uses one directory under the dataset root:

```text
data/
  insert_hole/
    zarr_force/
      seed*.zarr/
    assets/
      ftp1/
        caft_insert_hole/
          share_norm_stats_all_t0_zscore.json
          tactile_input_config.json
          UniVTACInsertHoleForceV2/
            independent_norm_stats_all_t0_zscore.json
            train_val_split.json
```

The task directories are:

| Task | Domain | Zarr directory |
| --- | --- | --- |
| `lift_bottle` | `UniVTACLiftBottlePaired` | `lift_bottle/zarr_force` |
| `pull_out_key` | `UniVTACPullOutKeyForceV2` | `pull_out_key/zarr_force` |
| `lift_can` | `UniVTACLiftCanForceV2` | `lift_can/zarr_force` |
| `put_bottle_in_shelf` | `UniVTACPutBottleInShelfForceV2` | `put_bottle_in_shelf/zarr_force` |
| `insert_hole` | `UniVTACInsertHoleForceV2` | `insert_hole/zarr_force` |
| `insert_tube` | `UniVTACInsertTubeForceV2` | `insert_tube/zarr_force` |

Each Zarr episode stores RGB observations, robot state, action chunks, and the two-pad tactile force array with shape `(T, 2, 9, 8, 3)`. The force array is in Newtons and uses the fixed local gelpad layout.

The per-task JSON in `configs/datasets/` contains relative paths. `scripts/train.py` resolves them against `--data-root`.

The normalization assets follow the FTP-1 convention:

```text
assets/ftp1/<repo_id>/<domain>/independent_norm_stats_all_t0_zscore.json
```

where `<repo_id>` is `caft_<task>`.

`train_val_split.json` and `tactile_input_config.json` are required by the
training configuration. `scripts/prepare_dataset.py` copies the split and
either copies a supplied tactile configuration or writes the canonical CAFT
configuration for the selected task.

```bash
uv run python scripts/prepare_dataset.py \
  --task insert_hole \
  --zarr-dir /path/to/zarr_force \
  --norm-stats /path/to/independent_norm_stats_all_t0_zscore.json \
  --train-val-split /path/to/train_val_split.json \
  --output-root data
```

Use `--share-norm-stats` to include the shared normalization file and
`--tactile-input-config` to override the canonical tactile configuration.
