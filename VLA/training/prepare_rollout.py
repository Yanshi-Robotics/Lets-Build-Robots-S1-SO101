"""Prepare a finite base/sync rollout from saved recording and checkpoint metadata.

This does not load policy weights, instantiate processors, open cameras or move a robot.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import draccus
from preparation_common import dataset_contract, local_weights, policy_features, read_json, write_new_json


def check_processors(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        pipeline = read_json(checkpoint / name)
        if not isinstance(pipeline, dict) or not isinstance(pipeline.get("steps"), list):
            raise ValueError(f"Invalid processor configuration structure: {name} requires a steps list")
        for step in pipeline["steps"]:
            if not isinstance(step, dict) or not any(isinstance(step.get(key), str) and step[key].strip() for key in ("registry_name", "class")):
                raise ValueError(f"Invalid processor step structure: {name} requires registry_name or class")
            state = step.get("state_file")
            if state:
                target = (checkpoint / state).resolve()
                if not target.is_relative_to(checkpoint) or not target.is_file():
                    raise ValueError(f"Missing or external processor state: {state}")


def prepare(checkpoint, recording_config, root, repo_id, duration, action_steps=None, device="cuda", task=None):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("An explicit finite positive duration is required; zero means unbounded upstream")
    data = dataset_contract(root, recording_config=recording_config, require_provenance=True, repo_id=repo_id)
    selected_task = data["recording"]["dataset"]["single_task"] if task is None else task
    if selected_task not in data["tasks"]:
        raise ValueError(f"Requested rollout task is absent from training dataset metadata: {selected_task!r}")
    checkpoint = local_weights(checkpoint)
    check_processors(checkpoint)
    raw = read_json(checkpoint / "config.json")
    kind = raw.get("type")
    if kind == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig as Config
    elif kind == "pi05":
        from lerobot.policies.pi05.configuration_pi05 import PI05Config as Config
    elif kind == "groot":
        from lerobot.policies.groot.configuration_groot import GrootConfig as Config
    else:
        raise ValueError("Expected a saved LeRobot smolvla/pi05/groot checkpoint package")
    if raw.get("use_relative_actions") or raw.get("use_delta_joint_actions_aloha"):
        raise ValueError("LeRobot 0.6.1 sync rollout does not support relative-action policies")
    cfg = draccus.decode(Config, {k: v for k, v in raw.items() if k != "type"} | {"device": "cpu"})
    inputs, outputs = policy_features(data)
    def signature(features):
        return {key: (feature.type, tuple(feature.shape)) for key, feature in features.items()}
    if signature(cfg.input_features) != signature(inputs) or signature(cfg.output_features) != signature(outputs):
        raise ValueError("Checkpoint feature shapes/keys differ from actual training metadata")
    if action_steps is not None:
        if type(action_steps) is not int or action_steps < 1 or action_steps > cfg.chunk_size:
            raise ValueError("action-steps must be a positive integer no larger than checkpoint chunk_size")
        cfg.n_action_steps = action_steps
    cfg.pretrained_path, cfg.push_to_hub, cfg.device = checkpoint, False, device
    from lerobot.configs import PreTrainedConfig
    # Import configuration classes only. Neither class creates hardware instances.
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig  # noqa: F401
    from lerobot.rollout.configs import RolloutConfig
    result = {"robot": copy.deepcopy(data["recording"]["robot"]), "policy": draccus.encode(cfg, PreTrainedConfig),
              "strategy": {"type": "base"}, "inference": {"type": "sync"},
              "fps": data["info"]["fps"], "duration": duration, "task": selected_task,
              "device": device, "return_to_initial_position": False, "display_data": False,
              "play_sounds": False, "resume": False, "use_torch_compile": False}
    # RolloutConfig post-init reads CLI path overrides. Programmatic preparation must not
    # inherit unrelated process flags; no policy.path is passed, so decoding stays local.
    from unittest.mock import patch
    with patch("sys.argv", ["prepare_rollout.py"]):
        draccus.decode(RolloutConfig, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--recording-config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="The exact exported training root used for the checkpoint")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--action-steps", type=int, help="Execution segment length; <= saved policy chunk_size")
    p.add_argument("--task", help="Optional exact task instruction from training metadata (overrides recording-config single_task)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    if a.config.exists():
        raise ValueError("Use a new config path; existing configuration is preserved")
    result = prepare(a.checkpoint, a.recording_config, a.root, a.repo_id, a.duration, a.action_steps, a.device, task=a.task)
    write_new_json(a.config, result)
    print(json.dumps({"config": str(a.config), "schema": "LeRobot 0.6.1 RolloutConfig", "duration": a.duration,
                      "strategy": "base", "inference": "sync", "action_steps": result["policy"]["n_action_steps"],
                      "joint_units": "degrees" if result["robot"]["use_degrees"] else "legacy normalized range",
                      "gripper_scale": "0-100", "return_to_initial_position": False,
                      "task": result["task"], "model_created": False, "hardware_opened": False,
                      "acceptance": "configuration only; actual operator stop and robot cycle remain unverified"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
