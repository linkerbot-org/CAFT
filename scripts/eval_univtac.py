#!/usr/bin/env python3
"""Evaluate a prepared CAFT + FTP-1 checkpoint on one UniVTAC task."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from caft.tactile_history import CAFT_HISTORY_OFFSETS
from caft.tactile_history import TactileHistory
from caft.tasks import TASKS
from scripts.univtac.fem_force_exporter import ForceArrayExporter


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Prepared task checkpoint; defaults to checkpoints/caft-ftp1/<task>",
    )
    parser.add_argument("--univtac-root", required=True, type=Path, help="Path to the UniVTAC repository")
    parser.add_argument("--save-root", required=True, type=Path, help="Output directory for rollout results")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=0, help="0 uses the task step limit")
    parser.add_argument("--physics-steps-per-action", type=int, default=2)
    parser.add_argument("--uipc-velocity-tol", type=float, default=1e-7)
    parser.add_argument("--device", default="cuda", help="Device for CAFT inference")
    parser.add_argument("--sim-device", default=None, help="Optional Isaac Sim device override")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--chunk-first-n", type=int, default=20)
    parser.add_argument("--ensemble-k", type=float, default=0.01)
    parser.add_argument("--action-rep", choices=("relative", "absolute", "mix"), default="mix")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video-frequency", type=int, default=0)
    parser.add_argument(
        "--reference-attachments",
        action="store_true",
        help="Enable the reference gelpad attachment fallback used by the TacEx FEM setup",
    )
    return parser.parse_args()


def _load_eval_base(univtac_root: Path):
    scripts_dir = univtac_root / "scripts"
    eval_file = scripts_dir / "eval_ftp1.py"
    if not eval_file.is_file():
        raise FileNotFoundError(f"UniVTAC evaluator not found: {eval_file}")
    for path in (univtac_root, scripts_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("caft_univtac_eval_base", eval_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load UniVTAC evaluator: {eval_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _enable_reference_attachments() -> None:
    from collections import Counter

    from tacex.simulation_approaches.fem_based.sim.gelpad_info import CONSTRAIN_PTS
    from tacex.simulation_approaches.fem_based.sim.gelpad_info import SURFACE_FACES
    from tacex_uipc.sim.uipc_attachments import UipcIsaacAttachments

    original_attachment = UipcIsaacAttachments.compute_attachment_data

    def reference_attachment(path, points, tets, radius=5e-4, max_dist=1e-5):
        result = original_attachment(path, points, tets, radius, max_dist)
        if len(result[1]):
            return result
        if "gelsight_mini_case" not in path or len(points) != 169:
            raise RuntimeError(f"No attachment nodes for unsupported tactile mesh {path!r}")
        faces = Counter(
            tuple(sorted(t[list(ids)])) for t in tets for ids in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        )
        if any(faces[tuple(sorted(face))] != 1 for face in SURFACE_FACES["gsmini"]):
            raise RuntimeError("Bundled GelSight surface does not match the task mesh")
        ids = CONSTRAIN_PTS["gsmini"].tolist()
        offsets = UipcIsaacAttachments.compute_attachment_data_from_given_ids(path, points, tets, ids)
        return offsets, ids, result[2], points[ids], result[4]

    UipcIsaacAttachments.compute_attachment_data = staticmethod(reference_attachment)


def _evaluation_environment() -> dict[str, str | None]:
    """Record the UIPC and Isaac Lab installations used by this evaluation."""
    import isaaclab
    import pyuipc

    pyuipc_file = getattr(pyuipc, "__file__", None)
    isaaclab_file = getattr(isaaclab, "__file__", None)
    pyuipc_path = Path(pyuipc_file).resolve() if pyuipc_file else None
    isaaclab_path = Path(isaaclab_file).resolve() if isaaclab_file else None
    return {
        "pyuipc": str(pyuipc_path) if pyuipc_path else None,
        "uipc_backend_dir": str(pyuipc_path.parent) if pyuipc_path else None,
        "isaaclab": str(isaaclab_path) if isaaclab_path else None,
        "isaaclab_env": os.environ.get("ISAACLAB_PATH"),
    }


def _build_policy_class(base):
    class CAFTUniVTACPolicy(base.FTP1ChunkPolicy):
        """FTP-1 chunk policy with CAFT FEM-force history inputs."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.tactile_history = TactileHistory(CAFT_HISTORY_OFFSETS)
            self.exporters: dict[str, ForceArrayExporter] | None = None

        def reset(self) -> None:
            super().reset()
            self.tactile_history.reset()

        def bind_task(self, task) -> None:
            tactiles = task._tactile_manager.tactiles
            if not {"left_tactile", "right_tactile"}.issubset(tactiles):
                raise RuntimeError(f"Expected left_tactile/right_tactile, found {list(tactiles)}")
            self.exporters = {
                "left": ForceArrayExporter(tactiles["left_tactile"], shape=(9, 8)),
                "right": ForceArrayExporter(tactiles["right_tactile"], shape=(9, 8)),
            }

        def _read_force(self) -> np.ndarray:
            if self.exporters is None:
                raise RuntimeError("Policy is not bound to a UniVTAC task")
            left = self.exporters["left"].read()
            right = self.exporters["right"].read()
            force = np.stack([left["force_grid_N"], right["force_grid_N"]], axis=0).astype(np.float32)
            if force.shape != (2, 9, 8, 3) or not np.isfinite(force).all():
                raise ValueError(f"Invalid FEM force frame: {force.shape}")
            return force

        def infer_chunk(self, observation: dict[str, Any], prompt: str) -> np.ndarray:
            images: dict[str, np.ndarray] = {}
            if "observation" in observation and "head" in observation["observation"]:
                head = base._to_numpy_uint8(observation["observation"]["head"]["rgb"])
                images["camera_ego_rgb_0"] = base._resize_hwc_uint8(head, 224)
            if self._use_wrist_camera() and "wrist" in observation.get("observation", {}):
                wrist = base._to_numpy_uint8(observation["observation"]["wrist"]["rgb"])
                images["right_wrist_camera_rgb_0"] = base._resize_hwc_uint8(wrist, 224)
            if not images:
                raise ValueError("UniVTAC observation does not contain a camera image")

            qpos8 = base._get_qpos8(observation)
            state = base._build_state_from_univtac_qpos(qpos8, self.state_dim, self.mapping)
            history = self.tactile_history.append_and_sample(self._read_force())

            chunk = self.wrapper.infer(
                images=images,
                state=state,
                prompt=prompt,
                tactiles={self.tactile_key: history},
                tactile_function_areas={self.tactile_key: [0, 1]},
                tactile_sensors={self.tactile_key: self.tactile_sensor},
            )
            if chunk.ndim != 2 or chunk.shape[1] != self.action_dim:
                raise ValueError(f"Unexpected CAFT output shape {chunk.shape}, expected (H, {self.action_dim})")
            return chunk

    return CAFTUniVTACPolicy


def _run_episode(
    *,
    task,
    policy,
    prompt: str,
    seed: int,
    max_actions: int,
    physics_steps_per_action: int,
) -> dict[str, Any]:
    policy.reset()
    task.reset(seed=seed, instructions=[prompt])
    if not bool(getattr(task, "plan_success", True)):
        task.clean_cache(result="reset_failed")
        return {"seed": seed, "reset_success": False, "success": False, "actions": 0}

    if int(getattr(task.cfg, "video_frequency", 0)) > 0:
        initial_observation = task._get_observations()
        task.video_handler.write(task.get_frame_shot(initial_observation))

    policy.bind_task(task)
    success = False
    actions = 0
    while int(task.take_action_cnt) < max_actions:
        observation = task._get_observations()
        action = policy.act(observation, prompt)
        actions += 1
        executed, _ = task.take_action(
            torch.from_numpy(action).to(task.device).float(),
            action_type="qpos",
        )
        if not executed or not bool(getattr(task, "plan_success", True)):
            break

        for _ in range(physics_steps_per_action - 1):
            if task.eval_success or task.check_early_stop():
                break
            task._step()
            if task.check_success():
                task.eval_success = True
                break

        if task.eval_success:
            success = True
            break
        if task.check_early_stop():
            break

    task.clean_cache(result="success" if success else "failed")
    return {"seed": seed, "reset_success": True, "success": bool(success), "actions": actions}


def main() -> None:
    args = _parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.physics_steps_per_action < 1:
        raise ValueError("--physics-steps-per-action must be positive")
    if args.uipc_velocity_tol <= 0 or not np.isfinite(args.uipc_velocity_tol):
        raise ValueError("--uipc-velocity-tol must be positive and finite")

    univtac_root = args.univtac_root.expanduser().resolve()
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else (REPO_ROOT / "checkpoints" / "caft-ftp1" / args.task).resolve()
    )
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    save_root = args.save_root.expanduser().resolve()
    save_root.mkdir(parents=True, exist_ok=True)

    base = _load_eval_base(univtac_root)
    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args([])
    app_args.enable_cameras = True
    app_args.num_envs = 1
    app_args.headless = True
    app_args.livestream = 0
    if args.sim_device:
        app_args.device = args.sim_device
    app = AppLauncher(app_args).app

    try:
        if args.reference_attachments:
            _enable_reference_attachments()

        task_module = importlib.import_module(f"envs.{args.task}")
        env_cfg = task_module.TaskCfg()
        env_cfg.scene.num_envs = 1
        env_cfg.save_dir = save_root
        env_cfg.video_frequency = (
            0 if args.no_video else (args.video_frequency if args.video_frequency > 0 else env_cfg.video_frequency)
        )
        env_cfg.obs_data_type = {"camera": ["rgb"], "embodiment": ["joint"]}
        if hasattr(env_cfg, "uipc_sim") and hasattr(env_cfg.uipc_sim, "newton"):
            env_cfg.uipc_sim.newton.velocity_tol = float(args.uipc_velocity_tol)

        task = task_module.Task(env_cfg, mode="eval")
        task.sim._disable_app_control_on_stop_handle = True
        evaluation_environment = _evaluation_environment()
        print(f"[CAFT/UniVTAC] environment={json.dumps(evaluation_environment)}", flush=True)
        policy_cls = _build_policy_class(base)
        policy = policy_cls(
            checkpoint_dir=str(checkpoint),
            domain_name=TASKS[args.task].domain,
            device=args.device,
            num_inference_steps=args.num_inference_steps,
            tactile_key="right_tactile_gripper",
            tactile_sensor=TASKS[args.task].tactile_sensor,
            mapping=base.ActionMapping(gripper_slot_idx=28),
            chunk_first_n=args.chunk_first_n,
            action_rep=args.action_rep,
            use_temporal_ensemble=True,
            ensemble_K=args.ensemble_k,
        )
        policy.set_task(args.task)

        step_limit = int(env_cfg.step_lim)
        max_actions = step_limit if args.max_actions <= 0 else min(args.max_actions, step_limit)
        episodes = []
        try:
            for seed in range(args.seed_start, args.seed_start + args.episodes):
                result = _run_episode(
                    task=task,
                    policy=policy,
                    prompt=TASKS[args.task].prompt,
                    seed=seed,
                    max_actions=max_actions,
                    physics_steps_per_action=args.physics_steps_per_action,
                )
                episodes.append(result)
                completed = len(episodes)
                successes = sum(int(item["success"]) for item in episodes)
                print(
                    f"[CAFT/UniVTAC] task={args.task} seed={seed} "
                    f"{'success' if result['success'] else 'failed'} "
                    f"rate={successes}/{completed} ({successes / completed:.2%})",
                    flush=True,
                )
        finally:
            task.close()

        successes = sum(int(item["success"]) for item in episodes)
        summary = {
            "task": args.task,
            "domain": TASKS[args.task].domain,
            "checkpoint": str(checkpoint),
            "episodes": episodes,
            "success": successes,
            "total": len(episodes),
            "success_rate": successes / len(episodes),
            "environment": evaluation_environment,
            "physics_steps_per_action": args.physics_steps_per_action,
            "tactile_history": {
                "shape": [9, 2, 9, 8, 3],
                "offsets": list(CAFT_HISTORY_OFFSETS),
                "order": "oldest_to_newest",
            },
        }
        summary_path = save_root / "success_rate.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved evaluation summary to {summary_path}", flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
