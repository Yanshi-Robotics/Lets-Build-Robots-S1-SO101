"""Package one field-evaluated local SmolVLA checkpoint with its frozen evidence."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
from preparation_common import JOINT_FIELDS, dataset_contract, file_sha256, handover_training_identity, read_json
if __package__:
    from . import prepare_evaluation as evaluation
    from .run_handover_trial import native_outcome, smolvla_execution, trial_config
else:
    import prepare_evaluation as evaluation
    from run_handover_trial import native_outcome, smolvla_execution, trial_config

TASK_CATALOG = HERE.parent / "collection/tasks.json"


def inspect_video(path):
    if not path.is_file() or path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise ValueError("Supply a real local video file (or file#t=start,end)")
    info = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                           "-select_streams", "v:0", "-show_entries", "stream=codec_type:format=duration",
                           "-of", "json", str(path)], capture_output=True, text=True, check=True, timeout=30)
    meta = json.loads(info.stdout)
    duration = float(meta["format"]["duration"])
    if not meta.get("streams") or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Trial video has no measurable video stream")
    return file_sha256(path), duration


def verified_video(reference, directory, inspect):
    path_text, sep, span = reference.partition("#t=")
    path = (directory / path_text).resolve(strict=True)
    digest, duration = inspect(path)
    begin, end = map(float, span.split(",")) if sep else (0.0, duration)
    if not 0 <= begin < end <= duration:
        raise ValueError("Trial video interval is empty or outside the file")
    return digest, begin, end


def execution_receipt(directory, frozen, plan_hash, row):
    _, cfg, expected = trial_config(frozen, row["trial_id"], directory)
    expected.update(smolvla_execution(cfg))
    expected.update(evaluation_plan_sha256=plan_hash, launcher="lerobot.scripts.lerobot_rollout")
    file = directory / "trial-runs" / (row["trial_id"] + ".json")
    launched = file.with_suffix(".launch.json")
    source = read_json(launched)
    record = read_json(file)
    if (record.get("launch_sha256") != file_sha256(launched)
            or any(source.get(key) != value for key,value in expected.items())
            or any(record.get(key) != value for key,value in source.items())
            or type(record.get("returncode")) is not int
            or datetime.fromisoformat(record["ended_at"]) < datetime.fromisoformat(record["invoked_at"])):
        raise ValueError("Execution receipt differs from this evaluated checkpoint, task, or frozen launch")
    if source.get("mode") == "native-cli":
        cfg_path = (file.parent / (row["trial_id"]+".config.json")).resolve(strict=True)
        log = file.with_suffix(".terminal.log")
        if file_sha256(cfg_path) != expected["execution_config_sha256"] or file_sha256(log) != record.get("terminal_sha256"):
            raise ValueError("Native execution terminal log or frozen trial config changed")
        outcome = native_outcome(log.read_text(encoding="utf-8-sig"),cfg_path,source,record["returncode"],record["ended_at"])
        if not outcome["native_started"] or any(record.get(k) != v for k,v in outcome.items()):
            raise ValueError("Native rollout did not supply a matching real start")
    return {"run_receipt_sha256":file_sha256(file),
            "execution_config_sha256":expected["execution_config_sha256"],"execution_source":"real_so101"}


def trial_evidence(rows, selected, directory, frozen, plan_file):
    evidence, spans, counts = [], {}, {}
    plan_hash = file_sha256(plan_file)
    cached_video = lru_cache(maxsize=None)(inspect_video)
    for row in rows:
        if row["model"] != selected:
            continue
        if (row["started"] != "yes" or row.get("execution_source") != "real_so101"
                or any(row.get(key) not in ("yes", "no", "unknown") for key in
                       ("full_success", "collision", "intervention", "timeout")) or not row["video"].strip()):
            raise ValueError("Package requires 66 started, scored real_so101 trials with linked video evidence")
        provenance = execution_receipt(plan_file.parent, frozen, plan_hash, row)
        video, start, end = verified_video(row["video"], directory, cached_video)
        if any(start < stop and first < end for first, stop in spans.setdefault(video, [])):
            raise ValueError("Independent trials need distinct videos or nonoverlapping video intervals")
        spans[video].append((start,end))
        group = counts.setdefault(row["condition"], {"started":0,"full_success":0})
        group["started"] += 1
        group["full_success"] += int(row["full_success"] == "yes")
        evidence.append({key: row[key] for key in ("trial_id","condition","snack","started","full_success",
                          "collision","intervention","timeout")} | provenance | {"video_sha256":video,"start_s":start,"end_s":end})
    expected = {k:v["evaluation_per_snack"]*len(evaluation.TASKS) for k,v in evaluation.HANDOVER["conditions"].items()}
    if {k:v["started"] for k,v in counts.items()} != expected:
        raise ValueError("Real trial membership differs from the full handover66 protocol")
    return evidence, {"planned":sum(expected.values()), "started":len(evidence),
                      "full_success":sum(g["full_success"] for g in counts.values()), "by_condition":counts}


def training_evidence(train_root, package):
    manifest = read_json(train_root.parent / "source-manifest.json")
    dataset_ids = {"handover-v2":"local/handover_v2_train","handover-v3":"local/vla_train","snack-bar-v1":"local/bar_train"}
    if manifest.get("protocol") not in dataset_ids or manifest.get("train_repo_id") != dataset_ids[manifest["protocol"]]:
        raise ValueError("Use the original reviewed handover train export")
    config = next(s["recording_config"] for s in manifest["sources"]
                  if manifest["protocol"] in {"handover-v3", "snack-bar-v1"} or s["split"] == "train")
    data = dataset_contract(train_root, recording_config=config, require_provenance=True, repo_id=manifest["train_repo_id"])
    train_config_path = package / "train_config.json"
    trained = read_json(train_config_path)
    output = Path(trained["output_dir"]).resolve()
    if not package.is_relative_to(output/"checkpoints") or package.name != "pretrained_model":
        raise ValueError("Selected checkpoint must belong to the recorded training output")
    if (package.parent/"native-training-receipt.json").is_file():
        from native_evidence import verify_native_checkpoint
        training = verify_native_checkpoint(package, train_root)
        expected = handover_training_identity(train_root) | {
            "train_config_sha256":file_sha256(train_config_path), "checkpoint_sha256":file_sha256(package/"model.safetensors")}
        if any(training.get(k) != v for k,v in expected.items()) or type(training.get("checkpoint_step")) is not int or training["checkpoint_step"] < 1:
            raise ValueError("Native training receipt differs from the selected data or checkpoint")
        training = dict(training, training_updates=training["checkpoint_step"])
    else:
        effective = read_json(output/"course-effective-config.json")
        for configuration in (trained, effective["configuration"]):
            dataset = configuration["dataset"]
            if (dataset["repo_id"] != manifest["train_repo_id"] or Path(dataset["root"]).resolve() != train_root
                    or dataset.get("episodes") is not None):
                raise ValueError("Training did not use the full selected handover partition")
        identity = handover_training_identity(train_root)
        if effective.get("trainingData") != identity:
            raise ValueError("Current training data differ from the recorded optimizer initialization")
        updates = read_json(output/"course-resource-summary.json")["updates"]
        step = read_json(package.parent/"training_state/training_step.json")["step"]
        if type(step) is not int or type(updates) is not int or not 0 < step <= updates:
            raise ValueError("Checkpoint step has no matching training updates")
        training = identity | {"checkpoint_sha256":file_sha256(package/"model.safetensors"),
                               "train_config_sha256":file_sha256(train_config_path), "training_updates":updates,
                               "checkpoint_step":step}
        expected_receipt = identity | {"checkpoint_sha256": training["checkpoint_sha256"],
                                       "train_config_sha256": training["train_config_sha256"], "checkpoint_step": step}
        if read_json(package.parent / "course-training-receipt.json") != expected_receipt:
            raise ValueError("Weights or data identity differ from the native checkpoint writer receipt")
    info = data["info"]
    if manifest["protocol"] == "handover-v2" and info["total_episodes"] != 120:
        raise ValueError("Training root must contain the 120 reviewed training members")
    recording = data["recording"]["robot"]
    camera_fields = ("type","width","height","fps","fourcc","rotation")
    observation = {"state_names":info["features"]["observation.state"]["names"],
                   "action_names":info["features"]["action"]["names"],
                   "position_units":{"arm_joints":"degrees","gripper":"percent (RANGE_0_100)"},
                   "camera_convention":{key:{field:camera[field] for field in camera_fields}
                                        for key,camera in recording["cameras"].items()}}
    if observation["action_names"] != JOINT_FIELDS or not recording["use_degrees"]:
        raise ValueError("Unexpected SO-101 action unit or order")
    return training, observation


def bundle_inputs(package, cfg, frozen_hashes, vlm_hashes):
    names = {"config.json","model.safetensors","policy_preprocessor.json","policy_postprocessor.json"}
    for name in ("policy_preprocessor.json","policy_postprocessor.json"):
        for s in read_json(package/name)["steps"]:
            if s.get("state_file"):
                names.add(s["state_file"])
    paths = {}
    for name in sorted(names):
        path=(package/name).resolve(strict=True)
        if Path(name).is_absolute() or not path.is_relative_to(package) or file_sha256(path) != frozen_hashes.get(name):
            raise ValueError(f"Checkpoint asset changed or escapes the package: {name}")
        paths[name]=path
    assets = evaluation.local_vlm_assets(package, cfg)
    if {name: file_sha256(path) for name, path in assets.items()} != vlm_hashes:
        raise ValueError("VLM or tokenizer assets have changed since field evaluation")
    paths.update({"vlm-assets/" + name: path for name, path in assets.items()})
    return paths


def package_handover(plan_path, trials_path, model, train_root, output):
    """Refuse to create the destination until inputs and physical scoring are checked."""
    if output.exists():
        raise ValueError("Choose a new deployment bundle directory")
    stored=read_json(plan_path)
    if stored.get("plan",{}).get("protocol")!="handover66":
        raise ValueError("Use the frozen handover66 evaluation plan")
    current,expected=evaluation.freeze_plan(stored["plan"])
    if any(stored.get(k)!=current.get(k) for k in ("model_contracts","plan_sha256","protocol_sha256","execution_configs")):
        raise ValueError("Frozen evaluation, model or execution configuration changed")
    with trials_path.open(newline="", encoding="utf-8-sig") as stream:
        rows=list(csv.DictReader(stream))
    evaluation.summarize(stored,rows,verified_plan=(current,expected))
    matches=[m for m in stored["plan"]["models"] if m["name"]==model]
    if len(matches)!=1:
        raise ValueError("Select one evaluated checkpoint by its exact plan name")
    selected=matches[0]
    package=Path(selected["checkpoint"]).resolve(strict=True)
    if output.resolve().is_relative_to(package) or output.resolve().is_relative_to(train_root.resolve()):
        raise ValueError("Bundle destination must be outside source materials")
    execution_path=Path(selected["execution_config"])
    cfg=read_json(execution_path)
    if cfg["policy"]["type"]!="smolvla" or cfg["policy"].get("n_action_steps")!=1:
        raise ValueError("Use a native SmolVLA actually evaluated with synchronous single-step replanning")
    execution_device = smolvla_execution(cfg)
    if execution_device["policy_device"] not in {"cpu", "cuda", "mps"}:
        raise ValueError("NERV supports the evaluated devices cpu, cuda or mps; select a matching EP21 run")
    if (cfg.get("use_torch_compile", False) or cfg.get("rename_map") or cfg["policy"].get("adapt_to_pi_aloha")
            or type(cfg.get("fps")) not in (int, float) or not math.isfinite(cfg["fps"]) or cfg["fps"] <= 0):
        raise ValueError("Use a finite explicit control rate and native synchronous SO-101 inputs and actions")
    for step in read_json(package / "policy_preprocessor.json")["steps"]:
        if step.get("registry_name") == "rename_observations_processor" and step["config"].get("rename_map"):
            raise ValueError("The saved input names must match the native handover deployment")
    original = read_json(package / "config.json")
    runtime_options = {"pretrained_path", "n_action_steps", "device", "push_to_hub"}
    if any(original.get(key) != cfg["policy"].get(key)
           for key in (original.keys() | cfg["policy"].keys()) - runtime_options):
        raise ValueError("Evaluation changed a policy setting that the packaged native model cannot reproduce")
    training,observation=training_evidence(train_root.resolve(),package)
    if cfg["robot"]["use_degrees"] is not True or any(
            any(cfg["robot"]["cameras"][key].get(k)!=v for k,v in expected.items())
            for key,expected in observation["camera_convention"].items()):
        raise ValueError("Evaluated camera settings or units differ from training")
    trials,counts=trial_evidence(rows,model,trials_path.parent,stored,plan_path)
    model_hash=training["checkpoint_sha256"]
    scores={"protocol":"handover66","model":model,"checkpoint_sha256":model_hash,
            "evaluation_plan_sha256":file_sha256(plan_path),"trials_sha256":file_sha256(trials_path),
            "trial_counts":counts,"trials":trials}
    execution={**execution_device,"policy_type":"smolvla","n_action_steps":1,"checkpoint_sha256":model_hash,
               "execution_config_sha256":file_sha256(execution_path),"strategy":"base","inference":"sync",
               "return_to_initial_position":False,"duration_s":cfg["duration"],"control_rate_hz":cfg["fps"]}
    inputs=bundle_inputs(package,read_json(package/"config.json"),stored["model_contracts"][model]["package_files"],
                         stored["model_contracts"][model]["vlm_files"])
    hashes={name:file_sha256(path) for name,path in inputs.items()}
    contract=dict(schema_version=1,protocol=training["protocol"],evaluation_protocol="handover66",policy_type="smolvla",
                  n_action_steps=1,checkpoint_sha256=model_hash,task_catalog_sha256=file_sha256(TASK_CATALOG),
                  train_manifest_sha256=training["train_manifest_sha256"],episode_map_sha256=training["episode_map_sha256"],
                  train_info_sha256=training["train_info_sha256"],evaluation_plan_sha256=scores["evaluation_plan_sha256"],
                  trials_sha256=scores["trials_sha256"],execution_config_sha256=execution["execution_config_sha256"],
                  **observation,trial_counts=counts,evidence_files={},checkpoint_files=hashes)
    output.mkdir(parents=True,exist_ok=False)
    for name,path in inputs.items():
        target=output/name
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(path,target)
        if file_sha256(target)!=hashes[name]:
            raise ValueError("Input changed during deployment copy; preserve partial output and retry in a new directory")
    shutil.copyfile(TASK_CATALOG,output/"task-instructions.json")
    if file_sha256(output/"task-instructions.json")!=contract["task_catalog_sha256"]:
        raise ValueError("Task catalog changed during deployment copy")
    (output/"evidence").mkdir()
    for name,value in (("training",training),("observation",observation),("execution",execution),("evaluation",scores)):
        filename=f"evidence/{name}.json"
        (output/filename).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        contract["evidence_files"][filename]=file_sha256(output/filename)
    with (output/"handover-contract.json").open("x",encoding="utf-8") as stream:
        json.dump(contract,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    return contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("frozen-plan","trials","train-root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",required=True)
    a=p.parse_args()
    result=package_handover(a.frozen_plan,a.trials,a.model,a.train_root,a.output)
    print(json.dumps({"bundle":str(a.output),"checkpoint_sha256":result["checkpoint_sha256"],"trials":result["trial_counts"]}))


if __name__=="__main__":
    main()
