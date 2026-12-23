#!/usr/bin/env python3
"""Run CAFT + FTP-1 inference from a prepared checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.inference import validate_state_input
from caft.inference import validate_tactile_inputs
from openpi.policies import FTP1InferenceWrapper


def _tactile_metadata(
    wrapper: FTP1InferenceWrapper,
) -> tuple[dict[str, str], dict[str, list[int]], dict[str, tuple[int, ...]]]:
    config_path = wrapper.tactile_input_config_file or wrapper.model_config.tactile_input_config_file
    if not config_path:
        fallback = wrapper.ckpt_dir / "tactile_input_config_file.json"
        config_path = str(fallback) if fallback.is_file() else None
    if not config_path:
        return {}, {}, {}
    data = json.loads(Path(config_path).read_text())
    domain = data.get(wrapper.domain_name)
    if domain is None and len(data) == 1:
        domain = next(iter(data.values()))
    if domain is None:
        raise ValueError(f"Domain {wrapper.domain_name!r} not found in tactile config {config_path}")
    sensors = {key: value["sensor"] for key, value in domain.items() if isinstance(value, dict) and "sensor" in value}
    areas = {key: list(value.get("function_areas", [])) for key, value in domain.items() if isinstance(value, dict)}
    shapes = {
        key: tuple(int(dim) for dim in value["shape"])
        for key, value in domain.items()
        if isinstance(value, dict) and "shape" in value
    }
    return sensors, areas, shapes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="NPZ with state, prompt, image__*, and tactile__* arrays; tactile arrays omit the batch dimension",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = FTP1InferenceWrapper(
        checkpoint_dir=str(args.checkpoint),
        domain_name=args.domain,
        device=args.device,
        num_inference_steps=args.num_inference_steps,
    )
    print(
        json.dumps(
            {
                "checkpoint": str(wrapper.ckpt_dir),
                "domain": args.domain,
                "state_dim": wrapper.get_state_dim(),
                "action_horizon": wrapper.get_action_horizon(),
            },
            indent=2,
        )
    )
    if args.input is None:
        return
    if args.output is None:
        raise ValueError("--output is required when --input is provided")

    data = np.load(args.input, allow_pickle=False)
    images = {key.removeprefix("image__"): data[key] for key in data.files if key.startswith("image__")}
    tactiles = {key.removeprefix("tactile__"): data[key] for key in data.files if key.startswith("tactile__")}
    if not images:
        raise ValueError("Input NPZ must contain at least one image__* array")
    state = np.asarray(data["state"], dtype=np.float32)
    if state.ndim == 1:
        state = state[None]
    validate_state_input(state, wrapper.get_state_dim())
    if "prompt" not in data:
        raise KeyError("Input NPZ must contain a scalar string array named 'prompt'")
    prompt = str(np.asarray(data["prompt"]).item())
    tactile_sensors, tactile_areas, tactile_shapes = _tactile_metadata(wrapper)
    validate_tactile_inputs(tactiles, tactile_shapes)
    action_mask = data.get("action_mask", None)

    action = wrapper.infer(
        images=images,
        state=state,
        prompt=prompt,
        tactiles=tactiles or None,
        tactile_function_areas=tactile_areas or None,
        tactile_sensors=tactile_sensors or None,
        action_mask=action_mask,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, action)
    print(f"Saved action chunk to {args.output} with shape {tuple(action.shape)}")


if __name__ == "__main__":
    main()
