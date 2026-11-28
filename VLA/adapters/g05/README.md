# G0.5 SO-101 few-shot preparation

Local course candidate for GalaxeaVLA revision `89f2322b4ad016e192437adc1a2c253b05bab246`. Preparation is CPU data work; it does not install dependencies, load a model, train, start a server or touch hardware. Use the existing LeRobot 0.6.1 recording environment from the **course repository root** for preparation. Keep the pinned upstream model environment and its LeRobot 0.5.2 robot-client environment separate.

## Freeze actual inputs

Copy `templates/fewshot.example.json` to `configs/g05-fewshot.json`. Fill the local public `.pt` checkpoint and its paired `dataset_stats.json`, actual train/dev roots, recording-unit configuration and EP17 `episode-map.json`, five ordered training episode IDs, independent development episode IDs, and explicit positive steps/batch. Empty IDs and recipe values fail rather than inventing demonstrations. The 1-demo branch uses the **first member of the same five-member list**. For a handover-v2 export, the preparation plan identifies the snack and observed branch of each selected member. Include those fields alongside the 0/1/5 results. All three branches initialize independently from the same hashed public base; the 0-demo branch is not trained.

The default checks the fixed Git revision and exact source files, hashes local inputs and prints the complete proposed branch plan:

```bash
python VLA/adapters/g05/prepare_experiment.py --plan configs/g05-fewshot.json --upstream vendor/GalaxeaVLA --output outputs/g05-preparation-01
```

For already-exported EP17 data, `recording_config` is one original recording snapshot for a snack represented in that split, e.g. `records/vla/mahua/recording.json`. The tool verifies the adjacent `source-manifest.json`, its frozen map hash, every participating batch's recording-config hash, raw root, repo ID and exact task; each source passes the shared recording resume preflight. Original raw roots and configs must remain available. The exported root must be exactly the map directory's `train` or `dev` child, with the corresponding manifest repo ID. The mapper preserves original source/root/episode and batch identity and rejects train/dev overlap. A raw dataset instead needs its actual recording configuration and explicit `batch`; its resolved root and repo ID must match the saved configuration exactly. Use separate raw batches for development. Both arms, two camera parameters, fixed task and explicit degree units are checked through the shared recording checker. Local episode/frame/image/video references are verified before export; all LeRobot Hub fallbacks are explicitly disabled.

## Export and prepare the official task configuration

```bash
python VLA/adapters/g05/prepare_experiment.py --plan configs/g05-fewshot.json --upstream vendor/GalaxeaVLA --output outputs/g05-preparation-01 --apply --install-configs
```

`--apply` uses the official pinned `split_dataset` to select complete episodes, then changes **only new exports**: state/actions use the official client's affine arm-to-model transform. Mean, standard deviation, extrema and complementary quantiles are transformed from the measured selected-member statistics, including each episode's statistics. Image data, time and task text retain the official split behavior. Source datasets remain unchanged. Every export stores a source hash/member/coordinate provenance file.

The fixed client uses five degree-based joints and an unchanged 0–100 gripper. Its signs and offsets are parsed from the verified upstream source, not guessed from value ranges. Both state and action need the same conversion: a camera-key rename alone would produce inconsistent training and deployment coordinates. The canonical upstream adapter maps top to exterior, wrist to wrist_right, and supplies a zero image for the absent wrist_left slot.

`dataset.py` is a functional adapter that selects separate converted train and dev roots according to the official trainer's `is_training_set` flag. Automatic `val_set_proportion` is zero, so the 1-demo and 5-demo groups retain **all 1/5 training episodes**, and development remains independent. Training statistics are freshly computed by the official processor from that branch's converted training members; development statistics do not feed normalization. The 0-demo model keeps its paired public-base statistics. This choice must be disclosed alongside few-shot results.

The output has `datasets/train-1`, `datasets/train-5`, `datasets/dev`, `preparation-plan.json`, and candidate YAML under `configs/task/<experiment_name>/`. `--install-configs` additionally writes those new YAMLs under the upstream repository's `configs/task`; it refuses an existing task name. Without it, inspect the candidate files before installing them. Use a new output for any changed input or attempt.

## Official training and serving remain separate

In the prepared upstream model environment, set `COURSE_ROOT` to the course clone's absolute path and `G05_OUTPUT_DIR` to the preparation plan's explicit runs path; add the course root and fixed upstream `src` to `PYTHONPATH`. From the pinned upstream root:

```bash
export PYTHONPATH="$COURSE_ROOT:$PWD/src:${PYTHONPATH:-}"
export G05_OUTPUT_DIR="$COURSE_ROOT/outputs/g05-preparation-01/runs"
bash scripts/run/finetune.sh 1 configs/task/snacks-fewshot-01/g05-1.yaml
```

That command starts real training and requires appropriate authorization/resources. The `1` before the task path requests one GPU; it is not the demonstration count. The YAML fixes seed 42, fresh optimizer/step state, shared initialization, explicit steps/batch and disabled online logging. The output path follows upstream Hydra's `<G05_OUTPUT_DIR>/<task-choice>/<exp_name>`; the preparation plan records the resolved branch paths. The 5-demo command uses `g05-5.yaml`. Keep the resulting checkpoint, processor/config and freshly generated `dataset_stats.json` together. The 0-demo serving command uses the original base checkpoint; trained groups use their actual saved checkpoint paths.

**Do not use upstream `--dry-run` as a pure configuration check.** In this fixed revision its implementation still checks CUDA, loads a model, and runs a one-step train/evaluation path. The preparation tool above does none of those actions. Official `start_server.sh` remains the server entry; `start_client.sh` is a real robot client and needs separate device review. Its built-in home/intervention behavior must never be reported as a learned Rest return.

## Pinned sources and evidence limits

- [SO client frame convention and unchanged gripper](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/experiments/so100/so100_policy_client.py)
- [Canonical camera adapter](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data/so100_canonical_dataset.py)
- [SO data layout](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/data/so100.yaml)
- [Official trainer: data splits, statistics and dry-run behavior](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/scripts/finetune.py)

CPU fixtures validate member isolation, affine round trips and transformed statistics. They do not establish that a real base checkpoint reloads, fine-tuning converges, native model outputs are appropriate, or physical handover works. Keep license/checkpoint verification, actual model execution and robot evaluation separate.
