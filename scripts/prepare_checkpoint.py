#!/usr/bin/env python3
"""Convert a training checkpoint into a self-contained Hugging Face checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.checkpoint import PRIVATE_PATH_MARKERS
from caft.checkpoint import copy_inference_normalization
from caft.checkpoint import sanitize_model_config
from caft.encoder import extract_coordinate_grid
from caft.tactile_history import CAFT_HISTORY_OFFSETS
from caft.tasks import TASKS


def _check_for_private_paths(root: Path) -> None:
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".yaml", ".yml", ".md"}:
            continue
        text = path.read_text(errors="ignore")
        for marker in PRIVATE_PATH_MARKERS:
            if marker in text:
                raise ValueError(f"Private absolute path remains in {path}: {marker}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Checkpoint step directory, e.g. .../19999")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--caft-encoder", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not (source / "model.safetensors").is_file():
        raise FileNotFoundError(source / "model.safetensors")
    if not (source / "hpt_tokenizer").is_dir():
        raise FileNotFoundError(source / "hpt_tokenizer")
    for name in ("model_config.json", "tactile_input_config_file.json"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    output.mkdir(parents=True)
    for name in ("model.safetensors", "tactile_input_config_file.json"):
        shutil.copy2(source / name, output / name)
    shutil.copytree(source / "hpt_tokenizer", output / "hpt_tokenizer")

    model_config = json.loads((source / "model_config.json").read_text())
    model_config = sanitize_model_config(model_config)
    (output / "model_config.json").write_text(json.dumps(model_config, indent=2) + "\n")

    normalization = output / "normalization"
    copied = copy_inference_normalization(source / "normalization", normalization)
    if copied == 0:
        raise FileNotFoundError(f"No inference normalization assets found under {source / 'normalization'}")
    if not any(path.name.startswith("share_norm_stats_") for path in normalization.iterdir()):
        raise FileNotFoundError(f"Shared normalization statistics are missing from {source / 'normalization'}")
    if not any(path.name.startswith("independent_norm_stats_") for path in normalization.rglob("*.json")):
        raise FileNotFoundError(f"Domain normalization statistics are missing from {source / 'normalization'}")
    extract_coordinate_grid(args.caft_encoder, normalization / "coordinate_grid.npy")

    spec = TASKS[args.task]
    (output / "task.json").write_text(
        json.dumps(
            {
                "task": spec.name,
                "domain": spec.domain,
                "tactile_sensor": spec.tactile_sensor,
                "prompt": spec.prompt,
                "action_joint_rep": "mix",
                "tactile_history": {
                    "shape": [9, 2, 9, 8, 3],
                    "offsets": list(CAFT_HISTORY_OFFSETS),
                    "order": "oldest_to_newest",
                },
            },
            indent=2,
        )
        + "\n"
    )
    _check_for_private_paths(output)
    print(output)


if __name__ == "__main__":
    main()
