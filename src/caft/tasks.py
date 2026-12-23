"""Task metadata shared by training, evaluation, and inference scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CAFT_TACTILE_KEY = "right_tactile_gripper"
CAFT_FORCE_SHAPE = (9, 2, 9, 8, 3)
CAFT_FUNCTION_AREAS = (0, 1)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    domain: str
    tactile_sensor: str
    prompt: str


_RAW_TASKS = {
    "lift_bottle": {
        "domain": "UniVTACLiftBottlePaired",
        "tactile_sensor": "UniVTACContactForce",
        "prompt": "grasp the bottle and lift it vertically, keeping its final base within 5 cm of the wall.",
    },
    "pull_out_key": {
        "domain": "UniVTACPullOutKeyForceV2",
        "tactile_sensor": "UniVTACContactForceV2",
        "prompt": "pull out the key.",
    },
    "lift_can": {
        "domain": "UniVTACLiftCanForceV2",
        "tactile_sensor": "UniVTACContactForceV2",
        "prompt": "grasp the can and lifts it vertically without slippage.",
    },
    "put_bottle_in_shelf": {
        "domain": "UniVTACPutBottleInShelfForceV2",
        "tactile_sensor": "UniVTACContactForceV2",
        "prompt": "grasp the bottle, then position it into the shelf cavity.",
    },
    "insert_hole": {
        "domain": "UniVTACInsertHoleForceV2",
        "tactile_sensor": "UniVTACContactForceV2",
        "prompt": "insert the stick to the hole.",
    },
    "insert_tube": {
        "domain": "UniVTACInsertTubeForceV2",
        "tactile_sensor": "UniVTACContactForceV2",
        "prompt": "insert the tube to the fixed slot.",
    },
}

TASKS: dict[str, TaskSpec] = {
    name: TaskSpec(
        name=name,
        domain=value["domain"],
        tactile_sensor=value["tactile_sensor"],
        prompt=value["prompt"],
    )
    for name, value in _RAW_TASKS.items()
}


def build_tactile_input_config(task: TaskSpec) -> dict[str, Any]:
    """Build the canonical tactile configuration for a CAFT UniVTAC task."""
    return {
        task.domain: {
            CAFT_TACTILE_KEY: {
                "shape": list(CAFT_FORCE_SHAPE),
                "function_areas": list(CAFT_FUNCTION_AREAS),
                "sensor": task.tactile_sensor,
                "type": "matrix",
            }
        }
    }
