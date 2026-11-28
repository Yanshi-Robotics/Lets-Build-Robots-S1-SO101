# Historical recovery experiment · continued SmolVLA fine-tuning

Historical recovery experiment for LeRobot **0.6.1**. The original tools export the earlier C0/C1 recovery data, inspect a new C1 run and compare development losses. CPU checks cover the contracts and synthetic dataset operations described below; they do not establish model quality or robot performance.

`continue_train.py` starts a **new** supervised run from a complete local C0 package. It reuses the official trainer and temporarily wraps that module's processor factory. The default preserves checkpoint statistics while retaining device, feature, rename and relative-action overrides. It never edits installed LeRobot files. A new optimizer, scheduler and step counter come from the official non-resume path. `--stats-source dataset` explicitly opts into dataset statistics; it is not the EP23 baseline.

C0 must include `config.json`, `model.safetensors`, both processor JSON files and every state file those configurations declare. Use a frozen checkpoint directory, not a moving `last` alias. The inspection command hashes the package and rejects missing state. Copy C0's resolved training recipe to a new course config; set the exported 156-episode training dataset and a new C1 output directory. Preserve and disclose the trainable scope, batch size, optimizer recipe, schedule and random seed. The course starting recipe uses batch 4, 20,000 steps, seed 42 and saving every 1,000 steps. These are teaching defaults, not validated optimums.

From the repository root, on Linux or macOS:

```sh
python3 -m VLA.recovery.continue_train --checkpoint ./checkpoints/C0/pretrained_model --config ./configs/smolvla-c1-train.json --episode-map ./data/recovery-export/episode-map.json --inspect-only
python3 -m unittest VLA.recovery.test_recovery VLA.recovery.test_prepare_data -v
```

On Windows PowerShell, use `python` with the same arguments. Actual CUDA training runs in the separately prepared Linux environment. Removing `--inspect-only` starts a training job; first inspect the resolved recipe, selected data, new output directory and available GPU resources.

## Data exports

`prepare_data.py` accepts a version 2 manifest with a `sources` array. Each entry declares a unique `id`, `group` (`old` / `new`), `split` (`train` / `dev`), local `root`, `repo_id` and an explicit `episodes` list of `{ "episode": 0, "batch": "collection-session-id" }`. Multiple recording roots can contribute to a partition, and the same root can contribute disjoint episodes through several entries. Relative paths are resolved against the current working directory; run these commands from the course repository root. Copy the template, replace the example paths/repository IDs with actual local exports, and list the actual complete episode indices; the empty template deliberately fails validation.

Use the existing EP17 `datasets/snacks-v1/train` and `dev` as **two old sources**, with `episode_map` pointing to `datasets/snacks-v1/episode-map.json` in both entries. Their local episode indices each start at zero. Copy the matching batch IDs from that map; do not reinterpret a dev episode index as an index in the old raw recording. The helper retains each matching original map row, its file hash, recording convention and source metadata hashes in `lineage`. It also discovers an EP17 `episode-map.json` immediately beside a source root when present. An explicit missing, ambiguous, incompatible or mismatched map is an error. For a derived EP17 dataset stored elsewhere, supply `episode_map` explicitly so its origin is not lost. Raw recovery datasets do not need an EP17 map.

Every raw source also needs its original `recording_config`. For old EP17 exports, retain the parent `source-manifest.json`: the helper follows its `recording_config` entries for the selected original roots. Alternatively, list those original configuration paths in the source's `recording_configs` array. Every selected raw origin must have saved evidence, and its configuration hash must match the original EP17 map's `sourceMetadataHashes`. A relocated identical config is accepted by hash; a newly invented replacement is not. Keep the original configurations available even when the raw videos are archived elsewhere.

The export checks both arms' explicit unit flags, identities, ports and calibration-directory references, the fixed Chinese tasks, and camera keys/dimensions/FPS/MJPG/rotation. All sources must use the same unit and camera conventions, including rotation. This verifies saved evidence and metadata; it does not open a device or prove current physical alignment. Missing unit evidence, a changed original config, mixed units or mixed camera rotations fails before creating the export. Known legacy normalized units remain unchanged when every source explicitly uses them; no numeric-range heuristic converts them to degrees.

Counts are aggregated across sources: old **120 train / 30 dev**, new **36 train / 12 dev**, total **198**. Identity is the resolved dataset root plus original local episode index, rather than `repo_id` alone. Duplicate selections through aliases, repeated upstream origins found in lineage and batch IDs crossing train/dev are rejected. Assign entire collection batches before making windows. Legacy `sources.old` / `sources.new` objects with `train` and `dev` arrays remain accepted and are normalized without changing their indices. They do not require combining EP17's already separated train and dev exports into a fake single root.

```sh
python3 -m VLA.recovery.prepare_data --manifest ./configs/recovery-splits.json --output ./data/recovery-export
python3 -m VLA.recovery.prepare_data --manifest ./configs/recovery-splits.json --output ./data/recovery-export --apply
```

The first command validates counts, selection identity, batch boundaries and available lineage without creating output. It is a structural plan, not a check that every dataset frame can be read. `--apply` requires complete **local** LeRobot 0.6.1 datasets. It disables Hub fallbacks, loads and compares every input before creating a new output directory, then uses official split/merge operations. A missing source, invalid episode or metadata mismatch fails before creating the output. A later disk, image or video error can leave a partial new export; preserve it for diagnosis and use another output directory for the next attempt.

The export contains source selections in `parts/<source-id>`, old train/dev in `old/train` and `old/dev`, new train/dev in `new/train` and `new/dev`, and **only** the combined 156 training episodes in `train`. Subset statistics are aggregated from selected episode statistics by the official functions; excluded and dev episodes are not training members. The new data retains truthful statistics even though the C1 baseline processor continues using C0 statistics. The 30 old and 12 new development episodes stay separate. `episode-map.json` preserves lineage, the global `mergedTrainEpisode` index, a unified `recordingConvention`, `recordingCameraConvention`, per-source `sourceRecordingProvenance` and explicit `derivedDatasets` identities. `source-manifest.json` preserves the input manifest's `training_repo_id`, and `normalized-source-manifest.json` records the resolved v2 sources. Metadata hashes identify the local inputs used. All raw and EP17 derived inputs remain unchanged.

For C1 rollout configuration preparation, pass `data/recovery-export/train` and its actual `training_repo_id` to `VLA/training/prepare_rollout.py`, together with the original EP17 recording config for the task being evaluated. The shared metadata checker follows the v2 lineage to that raw recording root and checks all 156 merged training indices. Use the actual saved C1 checkpoint and a new config filename. Preparing that configuration does not execute rollout or create a robot.

Inspect camera ordering, units, calibration identity and language labels yourself; matching feature shapes do not prove the same physical meaning. Preserve EP17's fixed Chinese model inputs and explicit angle-unit evidence. This helper does not convert units or infer missing calibration/recording conventions. Verify those before `--apply` and before training.

## CPU checks and limits

The original contract tests use fake checkpoint bytes and a fake control session. They check missing-state rejection, statistics selection, cleanup after exceptions, episode identity, partition leakage, stale inference and queue clearing. They do not load a real policy, demonstrate optimizer behavior at runtime, test video export, or move hardware. The separate `test_prepare_data` suite exercises actual LeRobot 0.6.1 split/merge on offline CPU synthetic data: 198 selected episodes, six-dimensional state/action, two 640×480 image streams, excluded high-valued episodes, separate development sets, train-only statistics, preserved Chinese labels, original recording evidence and EP17 lineage. It also checks original input hashes and rejects unknown/mixed units, wrong identities and camera rotation changes. These synthetic images do not test production MP4 encoding. Real recordings, model execution, training and robot validation remain separate checks.

To retain a complete synthetic cross-tool fixture for inspection, use a new directory:

```sh
python3 -m VLA.recovery.test_prepare_data --integration-fixture ./temp/recovery-cli-integration-001
```

This executes the actual export CLI, writes a clearly labeled **invalid dummy-weight** SmolVLA package, then invokes the rollout **configuration writer** and checks its output. It never loads those bytes as a model, starts inference or connects hardware. Preserve this fixture for diagnosis; it is not training data or a usable checkpoint.

`control_contract.py` is an executable interface contract, **not a robot driver**. The actual runner must support one control owner, generation IDs, cancellation of queued commands and logging of requested/sent/measured actions before physical handover testing. Missing measured fields remain missing. External resets cannot count as a learned Rest return.

## Sources

- [Pinned trainer](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/scripts/lerobot_train.py)
- [Processor factory](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/factory.py)
- [Dataset split / merge](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/datasets/dataset_tools.py)

## Development comparison and sampling provenance

`continue_train` requires `--episode-map <export>/episode-map.json`. The observer retains the official sampler and update call, records eligible anchors per source/episode, actual source membership of each batch, the resolved configuration, and trainable parameter names/shapes. Missing episode indices are explicitly counted. Distributed ranks write separate files. These hooks have CPU mock tests only.

`python -m VLA.recovery.evaluate_development --plan configs/recovery-development.json --output reports/development.json` checks a plan without loading a model. Add `--run-model` only when model execution is authorized and the pinned environment is ready. The plan contains `baseline`, a `candidates` list of `{name,path,step}`, and `datasets.old` / `datasets.new` with the exported development `root` and `repo_id`. `stride` defaults to 10.

Evaluation fixes frame anchors and Gaussian noise seeds, evaluates times 0.2/0.5/0.8, masks padded action rows via the official per-sample loss, averages within episodes, then equally across episodes. Checkpoint selection minimizes the worse of old/C0-old and new/C0-new loss ratios; ties use their mean, then the earlier saved step. Show both losses even if the selected candidate regresses. This is a declared teaching rule, not an optimality claim or robot-success metric. Actual model evaluation has not been run.

## Configuration templates

Copy `VLA/recovery/templates/recovery-splits.example.json` and `recovery-development.example.json` into your local `configs` directory and fill them from the actual datasets/checkpoints. Empty episode arrays are intentional: inventing 198 source episode IDs would conceal the collection plan. The split validator rejects the unfilled template. The helper never infers collection batches from trajectory length.

Create `configs/smolvla-c1-train.json` by copying the resolved C0 training recipe, then change only the derived dataset/output and declared training budget. Do not copy a partial example that silently falls back to a different model or optimizer recipe. Check `--inspect-only`, inspect the actual resolved run before training, and retain both files. Baseline/candidate processor state and policy configuration must match for the stated comparison (device/publication metadata may differ).
