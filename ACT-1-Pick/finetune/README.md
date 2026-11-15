# ACT adaptation to a new camera setup

Use an existing LeRobot 0.6.1 ACT package and a separate dataset recorded in the new environment. The operator records and runs the robot through the existing course procedures. `finetune_camera.py` never opens a motor port or camera.

Start with 10 accepted training episodes and 4 development episodes, balanced across two reproducible lighting conditions A/B. This is a pilot budget, not a minimum-data claim. Each demonstration must include release and empty-hand return to Rest. Copy `split.example.csv` to `split.csv`, then replace all example episode IDs and layout labels with reviewed records. Rejected recordings may stay in the dataset but are omitted from the split. Split whole episodes, not adjacent frames.

Run from the repository root in its activated environment:

```bash
python ACT-1-Pick/finetune_camera.py prepare --base-policy outputs/train/act_snack_in_box/checkpoints/100000/pretrained_model --source-dataset-root datasets/so101_snack_in_box_v1 --dataset-repo-id local/snack_new_camera --dataset-root datasets/snack_new_camera --split-file ACT-1-Pick/finetune/split.csv --action-units degrees --output-dir outputs/train/act_new_camera_r1 --config outputs/act_new_camera_r1.json
python ACT-1-Pick/finetune_camera.py preview --config outputs/act_new_camera_r1.json --output-dir outputs/act_new_camera_r1_preview
python ACT-1-Pick/finetune_camera.py train --config outputs/act_new_camera_r1.json --device cuda
python ACT-1-Pick/finetune_camera.py evaluate --config outputs/act_new_camera_r1.json --policy outputs/train/act_snack_in_box/checkpoints/100000/pretrained_model outputs/train/act_new_camera_r1/checkpoints/001000/pretrained_model outputs/train/act_new_camera_r1/checkpoints/002000/pretrained_model outputs/train/act_new_camera_r1/checkpoints/003000/pretrained_model outputs/train/act_new_camera_r1/checkpoints/004000/pretrained_model outputs/train/act_new_camera_r1/checkpoints/005000/pretrained_model --device cpu --output outputs/act_new_camera_r1_dev.json
```

Replace paths with your actual source checkpoint, source dataset and new dataset. `prepare` writes a new JSON file and hashes local model/data files; it does not train. `preview` writes original/augmented image sheets in a new directory. Review visibility before training. The `train` command uses compute: obtain the required authorization and submit through the machine's established GPU queue when applicable. No queue or external upload is started by preparation. CPU and MPS are explicit alternatives, not validated hardware configurations.

Training starts with a fresh optimizer. Both visual and other trainable ACT parameters are optimized; defaults are learning rates 1e-6/3e-6, batch 8, seed 1000, 5000 steps, saving every 1000 steps. The source action chunk and execution settings are retained. The in-process adapter removes dataset-statistics replacement from the trainer's processor factory, preserving saved normalization and inverse-normalization statistics. It restores the original factory on exit and does not edit site-packages. `train_config.json` alone cannot reproduce this behavior through the ordinary trainer: retain `camera_experiment.json` and this adapter. Existing output directories are refused, including interrupted runs; another attempt uses a new output and starts from the same base.

`evaluate` uses only development episodes, disables augmentation, converts uint8 camera frames to the same 0–1 input scale used by the trainer, excludes padded targets and removes demonstrated actions from prediction inputs. It ranks normalized open-loop action error and reports per-joint physical error. In degrees mode, arm joints are degrees and the gripper remains a 0–100 scale. It does not estimate closed-loop success. Missing checkpoints must be removed from the command after an interrupted run. Retain all evaluated candidates and errors, not only the selected model.

After selection and controlled smoke trials, freeze a checkpoint and run 10 independent attempts per lighting condition on reserved placements. Compare the original policy using the same arrangement when operation is appropriate. Stop unsafe groups rather than completing a quota; leave unexecuted rows blank. The experimental target is at least 8/10 autonomous completions in each condition, with no collision or takeover. Placement, release, policy-driven return to Rest and stop acknowledgement are distinct fields in `evaluation-template.csv`. Shutdown motion does not count as learned return. If final results inform tuning, arrange a fresh final set.

If warranted by failures, add 5 training episodes per round up to 20; freeze a new dataset/config version each time. Retain source packages, raw logs, split, configuration, hashes, camera/calibration settings, trial records and video. Numeric results are intentionally absent until the experiment is executed.

## Software verification

Run `python -m unittest discover -s tests -p test_camera_finetune.py -v`. For the optional actual-package CPU round-trip test, set `CAMERA_TEST_PACKAGE` to a local ACT pretrained_model directory and hide CUDA with `CUDA_VISIBLE_DEVICES=''`. This checks saved weights, processor statistics and prediction reload without optimizer updates or robot access. It is not evidence of new-environment training or transfer success.

## Explicit train-only pilot

For an exploratory run with only training demonstrations, `prepare --train-only-pilot` accepts 1–20 training episodes from the recorded lighting conditions and requires an empty development split. The default A/B train-and-development checks remain unchanged. Use `--steps`, `--save-freq`, and `--log-freq` to set the bounded run; their defaults remain 5000, 1000, and 100. A train-only pilot cannot run development ranking. Training loss is not independent validation or robot success.

The processor check keeps normalization tensors strict. It accepts only numerically identical one-element bookkeeping fields (counts and frame/episode metadata) serialized as scalars by LeRobot; it does not accept changed normalization means, scales, or vector shapes.

## Camera configuration

Copy `cameras.ep16.example.json` to `cameras.ep16.json`, replace both example camera indices using the camera-identification lesson, and check both views before recording. The example preserves 640×480, 30 fps and rotations 0/180; it does not identify cameras on your machine. Use the platform-specific recording commands in EP16 for Linux, macOS or PowerShell.

## Recorded five-episode example

The website also documents a five-episode, 1,000-step train-only pilot. Its released diagnostic fixture contains aggregate action errors, not images, model weights or an independent success-rate estimate. `tests/test_training_fit_diagnostic.py` uses that portable fixture and synthetic tensors. Run it with `python -m unittest discover -s tests -p test_training_fit_diagnostic.py -v`. Neither unit-test command runs model training, inference on a real checkpoint or robot hardware.
