"""Synthetic EP23 producer/consumer fixture; no model inference, training or hardware."""
import copy
import csv
import json
import subprocess
from pathlib import Path
from pprint import pformat
from unittest.mock import Mock, patch

from VLA.evaluation import package_handover as deploy, run_handover_trial as launch
from VLA.training import native_evidence


def write(path, document):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def exercise_synthetic_package(case, train, record):
    """Runs on a real local LeRobot export using synthetic events and dummy model bytes."""
    root = train.parent.parent
    output = root / "synthetic-training"
    repo = json.loads((train.parent/"source-manifest.json").read_text())["train_repo_id"]
    train_config = {"output_dir":str(output),"dataset":{"repo_id":repo,"root":str(train)},
                    "policy":{"type":"smolvla","pretrained_path":"dummy/base"},"batch_size":4,"resume":False,
                    "seed":42,"save_freq":1,"steps":1}
    training_source, registration = root/"native-candidate.json", root/"native-registration.json"
    write(training_source,train_config)
    native_evidence.begin(training_source,registration)
    package = output / "checkpoints/000001/pretrained_model"
    package.mkdir(parents=True)
    backbone = root / "synthetic-backbone"
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"):
        write(backbone / name, {"fixture":"synthetic"})
    (backbone / "model.safetensors").write_bytes(b"SYNTHETIC VLM; cannot execute")
    policy = {"type":"smolvla", "n_action_steps":16, "vlm_model_name":str(backbone),
              "load_vlm_weights":True,"device":"cpu","use_amp":False,"pretrained_path":str(package),
              "input_features":{"observation.state":{"type":"STATE","shape":[6]},
                                **{"observation.images."+key:{"type":"VISUAL","shape":[3,480,640]} for key in ("top","wrist")}},
              "output_features":{"action":{"type":"ACTION","shape":[6]}}}
    write(package / "config.json", policy)
    write(package / "policy_preprocessor.json", {"steps":[{"registry_name":"tokenizer_processor",
                                                           "config":{"tokenizer_name":str(backbone)}}]})
    write(package / "policy_postprocessor.json", {"steps":[]})
    (package / "model.safetensors").write_bytes(b"SYNTHETIC WEIGHTS; cannot execute")
    write(package / "train_config.json", train_config)
    identity = deploy.handover_training_identity(train)
    write(output / "course-effective-config.json", {"configuration":train_config,"trainingData":identity})
    write(output / "course-resource-summary.json", {"updates":1})
    write(package.parent / "training_state/training_step.json", {"step":1})
    write(package.parent / "course-training-receipt.json",
          identity | {"checkpoint_step":1,"checkpoint_sha256":deploy.file_sha256(package/"model.safetensors"),
                      "train_config_sha256":deploy.file_sha256(package/"train_config.json")})
    execution_path = root / "execution.json"
    write(execution_path, {"return_to_initial_position":False,"duration":60,"fps":30,"device":"cpu",
                           "strategy":{"type":"base"},"inference":{"type":"sync"},
                           "task":record["dataset"]["single_task"],"robot":record["robot"],
                           "policy":policy | {"n_action_steps":1}})
    study = root / "synthetic-unexecuted-evaluation"
    plan = {"schema_version":1,"protocol":"handover66","max_duration_s":60,
            "scene_protocol":"SYNTHETIC test fixture: no robot or training",
            "models":[{"name":"SYNTHETIC","checkpoint":str(package),"execution_config":str(execution_path)}]}
    frozen, rows = deploy.evaluation.freeze_plan(plan)
    plan_file = study / "frozen-plan.json"
    write(plan_file, frozen)
    for path, cfg in frozen["execution_configs"].items():
        write(study / path, cfg)
    csv_file = study / "trials.csv"

    def save_rows():
        with csv_file.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=deploy.evaluation.fields_for("handover66"))
            writer.writeheader()
            writer.writerows(rows)

    def export(name):
        return deploy.package_handover(plan_file, csv_file, "SYNTHETIC", train, root / name)

    unavailable = copy.deepcopy(frozen["execution_configs"][next(iter(frozen["execution_configs"]))])
    unavailable["policy"]["device"] = "cuda"
    with case.assertRaisesRegex(ValueError, "same explicit device"):
        launch.smolvla_execution(unavailable)
    save_rows()
    with case.assertRaisesRegex(ValueError, "66 started"):
        export("unmeasured")
    case.assertFalse((root / "unmeasured").exists())
    video = study / "synthetic-black-frames.mp4"
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=black:s=16x16:r=1:d=66",
                    "-threads","1","-c:v","mpeg4",str(video)], check=True)
    with patch.object(launch.subprocess, "Popen", side_effect=[Mock(wait=Mock(side_effect=[KeyboardInterrupt(),130])),
                                                       Mock(wait=Mock(return_value=7)),
                                                       *[Mock(wait=Mock(return_value=0)) for _ in range(64)]]) as fake:
        for i, row in enumerate(rows):
            if i == 2:
                import shlex
                from datetime import datetime
                path, receipt, _ = launch.reserve(plan_file,row["trial_id"],native=True)
                command = "+ lerobot-rollout "+shlex.quote("--config_path="+str(path))+" "+shlex.quote("--task="+row["task"])
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log = study/"native transcript with spaces.log"
                lines = [command, f"INFO {stamp} bot_rollout.py:1 Rollout strategy: base",
                         f"INFO {stamp} bot_rollout.py:1 Robot: so100_follower | FPS: 30 | Duration: 60.0s",
                         f"INFO {stamp} bot_rollout.py:1 Rollout setup complete, starting rollout...",
                         f"INFO {stamp} bot_rollout.py:2 Rollout finished"]
                log.write_text("\n".join(lines).replace(command,command+" --task=unexpected"))
                with case.assertRaisesRegex(ValueError,"without overrides"):
                    launch.finish_native(plan_file,row["trial_id"],log,0)
                case.assertEqual(launch.native_outcome(command+"\ncommand not found",path,receipt,127),
                                 {"native_started":False,"interrupted":False})
                case.assertTrue(launch.native_outcome("\n".join(lines[:-1]),path,receipt,130)["interrupted"])
                with case.assertRaisesRegex(ValueError,"reserved time interval"):
                    launch.native_outcome("\n".join(lines).replace(stamp,"2000-01-01 00:00:00"),path,receipt,0)
                log.write_text("\n".join(lines))
                case.assertTrue(launch.finish_native(plan_file,row["trial_id"],log,0)["native_started"])
                with case.assertRaisesRegex(ValueError,"already has"):
                    launch.finish_native(plan_file,row["trial_id"],log,0)
            else:
                case.assertEqual(launch.run(plan_file, row["trial_id"]), {0:130,1:7}.get(i,0))
            row.update(started="yes", execution_source="real_so101", full_success="no", collision="no",
                       intervention="yes", timeout="no", video=f"{video.name}#t={i},{i+1}",
                       notes="SYNTHETIC negative test; mocked process and generated black video")
        with case.assertRaises(FileExistsError):
            launch.run(plan_file, rows[0]["trial_id"])
        case.assertEqual(fake.call_count,65)
    case.assertTrue(json.loads((study/"trial-runs/SYNTHETIC-001.json").read_text())["interrupted"])
    skipped = copy.deepcopy(rows)
    skipped[0]["started"] = ""
    with case.assertRaisesRegex(ValueError,"every launched"):
        deploy.evaluation.account_for_launches(study, skipped)
    deploy.evaluation.account_for_launches(study, rows)
    save_rows()
    actual = export("synthetic-contract")
    case.assertEqual(actual["trial_counts"]["full_success"],0)
    case.assertEqual(actual["trial_counts"]["started"],66)
    for name in ("optimizer_state.safetensors","optimizer_param_groups.json","rng_state.safetensors"):
        (package.parent/"training_state"/name).write_bytes(b"synthetic optimizer bytes")
    training_log = Path(str(output)+".log")
    training_log.write_text("INFO synthetic native trainer "+pformat(train_config)+"\nINFO Checkpoint policy after step 1\n")
    native_evidence.finish(package,registration,training_log)
    native_package = export("synthetic-native-contract")
    case.assertEqual(native_package["trial_counts"],actual["trial_counts"])
    case.assertEqual(actual["checkpoint_files"]["vlm-assets/model.safetensors"],deploy.file_sha256(backbone/"model.safetensors"))
    with case.assertRaisesRegex(ValueError, "new deployment"):
        export("synthetic-contract")
    rows[0]["execution_source"]="simulation"
    save_rows()
    with case.assertRaisesRegex(ValueError,"real_so101"):
        export("simulation")
    rows[0]["execution_source"]="real_so101"
    rows[1]["video"]=rows[0]["video"]
    save_rows()
    with case.assertRaisesRegex(ValueError,"nonoverlapping"):
        export("overlap")
    rows[1]["video"]=f"{video.name}#t=1,2"
    save_rows()
    # Native LeRobot can name an individual GPU. NERV requires its exact registered device label.
    real_execution = execution_path.read_text()
    unsupported = json.loads(real_execution)
    unsupported["device"] = unsupported["policy"]["device"] = "cuda:0"
    write(execution_path, unsupported)
    unportable, _ = deploy.evaluation.freeze_plan(plan)
    write(plan_file, unportable)
    with case.assertRaisesRegex(ValueError, "NERV supports the evaluated devices"):
        export("unsupported-device")
    case.assertFalse((root/"unsupported-device").exists())
    execution_path.write_text(real_execution)
    write(plan_file, frozen)
    original = copy.deepcopy(frozen)
    (backbone/"tokenizer.json").write_text("{}")
    with case.assertRaisesRegex(ValueError,"changed"):
        export("changed-tokenizer")
    case.assertEqual(json.loads(plan_file.read_text()),original)
