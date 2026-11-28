# Recorded inputs for native MolmoAct2 inspection

From the course repository root, use the LeRobot 0.6.1 recording environment to extract both camera views, the arm state and the task text at one saved EP17 frame. Select the EP17 snapshot for that snack. Its source manifest identifies the operator's declaration or the retained native log. An existing saved-config batch can also use its original JSON. Read the snack’s qualified original indices from `records/vla/mahua/selection.json`, and choose a visible cue or response frame by reviewing the saved episode. The example below uses episode 0, frame 1. Replace both with the indices you verified in your recording.

```bash
batch=records/vla/mahua/recording.json
episode=0
frame=1
.venv/bin/python VLA/adapters/molmoact2/prepare_observation.py --recording-config "$batch" --episode "$episode" --frame "$frame" --check-only
.venv/bin/python VLA/adapters/molmoact2/prepare_observation.py --recording-config "$batch" --episode "$episode" --frame "$frame" --output "outputs/molmo-observations/$(basename "$(dirname "$batch")")-ep${episode}-f${frame}"
```

The recording snapshot supplies the repo ID and raw dataset directory. Select another snack’s recording snapshot to inspect its original saved frames. Older commands can still provide `--repo-id` and `--root` as exact cross-checks. The recording preflight verifies the follower and leader types, explicit degree flags, exact Chinese task, camera format, dimensions, FPS, rotation and distinct device IDs. Full extraction writes `top.png`, `wrist.png` and `observation.json` into a new output directory. Both images use the saved frame timestamp. The JSON records the task, six joint values, field order, units, coordinate convention and source hashes.

`--check-only` reads metadata, frame identity and hashes without decoding videos. Full extraction requires the local dataset reader and CPU video decoder; it makes no model calls. Missing local files fail instead of downloading a replacement. Source hashes cover the recording configuration, dataset metadata, parquet and camera videos.

The output deliberately retains the **recorded arm frame**, with five degree-based joints and the gripper's 0–100 scale. A six-element vector alone does not prove compatibility with `allenai/MolmoAct2-SO100_101` revision `152569fe57914d97be91055800035f54e250d009`. Before native model inspection, verify the checkpoint's coordinate transform, action semantics and normalization contract against these fields. No conversion to a LeRobot policy package is implemented or implied. Checkpoint-compatible native inference and robot execution remain separate tasks.
