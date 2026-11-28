"""Check a saved SmolVLA package; --sample runs one frozen CPU prediction."""
from __future__ import annotations
import argparse,json
from pathlib import Path

def metadata(path):
    required=["config.json","model.safetensors","policy_preprocessor.json","policy_postprocessor.json"]
    missing=[name for name in required if not (path/name).is_file()]
    if missing: raise ValueError("Incomplete package: "+", ".join(missing))
    cfg=json.loads((path/"config.json").read_text())
    for file in ["policy_preprocessor.json","policy_postprocessor.json"]:
        data=json.loads((path/file).read_text())
        for step in data.get("steps",[]):
            state=step.get("state_file")
            if state and not (path/state).is_file(): raise ValueError("Missing processor state: "+state)
    return {"package":str(path),"inputs":cfg.get("input_features"),"outputs":cfg.get("output_features"),"model_created":False}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--sample",action="store_true");p.add_argument("--repo-id");p.add_argument("--root",type=Path)
    a=p.parse_args();report=metadata(a.checkpoint)
    if a.sample:
        if not a.repo_id or not a.root: p.error("--sample requires --repo-id and --root")
        import torch
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        cfg=SmolVLAConfig.from_pretrained(a.checkpoint);cfg.device="cpu"
        policy=SmolVLAPolicy.from_pretrained(a.checkpoint,config=cfg);policy.eval();policy.reset()
        pre,post=make_pre_post_processors(cfg,pretrained_path=a.checkpoint,preprocessor_overrides={"device_processor":{"device":"cpu"}})
        sample=LeRobotDataset(a.repo_id,root=a.root)[0]
        observation={k:v for k,v in sample.items() if k.startswith("observation.")}
        observation["task"]=sample["task"]
        torch.manual_seed(42)
        with torch.inference_mode(): action=post(policy.select_action(pre(observation)))
        if action.numel()!=6 or not torch.isfinite(action).all(): raise ValueError("Expected six finite action components")
        report.update(model_created=True,robot_connected=False,action_shape=list(action.shape),action_finite=True,future_teacher_read=False)
    print(json.dumps(report,indent=2,default=str))
if __name__=="__main__": main()
