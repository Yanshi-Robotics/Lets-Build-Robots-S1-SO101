"""Three raw roots, independent final setups, actual native split and merge; no devices."""
import copy
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import draccus
import yaml
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

from VLA.collection import handover_v3 as v3
from VLA.collection.test_native_recording import config, save, terminal
from VLA.evaluation.test_package_handover import exercise_synthetic_package
from VLA.training.preparation_common import dataset_contract, handover_training_identity


def populate(root):
    output = root/"datasets/vla"
    review = root/"records/vla"
    (review/"logs").mkdir(parents=True)
    for slug,task in v3.SNACKS.items():
        raw = output/slug
        cfg = config(raw,slug,v3.TASKS[task])
        cfg["dataset"].update(repo_id="local/"+slug,num_episodes=3,video=False)
        save(raw,cfg,3)
        (review/"logs"/(slug+"-A8De23ub")).write_text(terminal(cfg,0,3),encoding="utf-8")
        cfg["resume"] = True
        cfg["dataset"].update(num_episodes=2,reset_time_s=70)
        save(raw,cfg,2)
        (review/"logs"/(slug+"-a.log")).write_text(terminal(cfg,3,2),encoding="utf-16")
        (review/"logs"/(slug+"-failedStart")).write_text("FileExistsError: raw directory already exists\n")
        source = v3.select(review,slug,3,[1] if slug=="mahua" else [],cwd=root)
        assert source["dev_start"]==3 and source["total_episodes"]==5
        assert len(source["recording_sessions"])==2
    return review,output


class ThreeSnackTests(unittest.TestCase):
    def test_default_native_log_discovery_and_continuous_count(self):
        with tempfile.TemporaryDirectory() as folder:
            review=Path(folder)
            logs=review/"logs"
            logs.mkdir()
            for name in ("mahua-xEL9z8hA","mahua-old.log","mahua-Windows.LOG","mahua-x.tmp",
                         "mahua-junk.log.bak","mahua-","guoren-other.log"):
                (logs/name).touch()
            (logs/"mahua-directory").mkdir()
            self.assertEqual({p.name for p in v3.native_logs(review,"mahua")},
                             {"mahua-xEL9z8hA","mahua-old.log","mahua-Windows.LOG"})
            from lerobot.configs.dataset import DatasetRecordConfig
            target=v3.SPEC["recording"]["first_invocation_saved_episodes_per_snack"]
            self.assertEqual(target,50)
            self.assertEqual(target,DatasetRecordConfig.__dataclass_fields__["num_episodes"].default)
    def test_ambiguous_or_empty_split_is_rejected(self):
        for boundary,excluded in [(0,[]),(5,[]),(2,[2,3,4]),(2,[0,1]),(2,[0,0]),(2,[5])]:
            with self.subTest(boundary=boundary,excluded=excluded),self.assertRaises(ValueError):
                v3.members(5,boundary,excluded)
        for end in (1,2,6,True):
            with self.assertRaisesRegex(ValueError,"dev-end"):
                v3.members(5,2,[],end)

    def test_native_commands_train_for_different_counts_and_signout(self):
        with tempfile.TemporaryDirectory(prefix="three snacks ") as folder:
            root=Path(folder)
            review,output=populate(root)
            manifest=v3.selections(review)
            with self.assertRaisesRegex(ValueError,"both merges"):
                v3.verify(review,output)
            cmds=v3.plan(manifest,review,output)
            self.assertEqual(len(cmds),5)
            for cmd in cmds:
                self.assertEqual(shlex.split(v3.render(cmd,"bash")),cmd)
                line = v3.render(cmd,"powershell")
                # Decode PowerShell single-quoted words, then exercise the native YAML argument type.
                import re
                traced=[s.replace("''","'") for s in re.findall(r"'((?:[^']|'')*)'(?= |$)",line)]
                self.assertEqual(len(traced),len(cmd)-1)
                for actual,wanted in zip(traced,cmd[1:]):
                    key,value = actual.split("=",1)
                    if key in ("--operation.roots","--operation.repo_ids","--operation.splits"):
                        self.assertEqual(yaml.safe_load(value),json.loads(wanted.split("=",1)[1]))
                argv = traced if cmd is cmds[0] else cmd[1:]
                proc=subprocess.run([sys.executable,"-m","lerobot.scripts.lerobot_edit_dataset",*argv],
                                    capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr[-1500:])
            verified=v3.verify(review,output)
            self.assertEqual(verified["counts"],{"train":8,"dev":6})
            self.assertEqual(v3.verify(review,output),verified)
            # The first recording budget changed after native v3 selection was introduced.
            # Revalidating a prior signed subset keeps that export's original protocol hash.
            old_manifest=dict(manifest,protocol_sha256=v3.ORIGINAL_V3_SHA256)
            import hashlib
            old_export=dict(verified,protocolSha256=v3.ORIGINAL_V3_SHA256,manifestSha256=hashlib.sha256(
                json.dumps(old_manifest,sort_keys=True).encode()).hexdigest())
            for filename,data in (("source-manifest.json",old_manifest),("episode-map.json",old_export)):
                v3.write(output/filename,data,editable=True)
            self.assertEqual(v3.verify(review,output),old_export)
            selected=[r for r in verified["episodeMap"] if r["snack"]=="mahua"]
            self.assertEqual([r["originalEpisode"] for r in selected if r["split"]=="train"],[0,2])
            self.assertEqual([r["originalEpisode"] for r in selected if r["split"]=="dev"],[3,4])
            source=review/"mahua/recording.json"
            contract=dataset_contract(output/"train",recording_config=source,repo_id="local/vla_train",require_provenance=True)
            self.assertEqual(contract["protocol"],"handover-v3")
            ident=handover_training_identity(output/"train")
            self.assertEqual((ident["training_episodes"],ident["development_episodes"]),(8,6))
            with self.assertRaisesRegex(ValueError,"train partition"):
                handover_training_identity(output/"dev")
            damaged=copy.deepcopy(manifest)
            damaged["sources"][0]["episodes"]["train"].append(3)
            with self.assertRaisesRegex(ValueError,"held-out setup"):
                v3.check_membership(damaged,verified)
            base=root/"synthetic-base"
            base.mkdir()
            (base/"config.json").write_text(json.dumps(draccus.encode(SmolVLAConfig(device="cpu"),PreTrainedConfig)))
            (base/"model.safetensors").write_bytes(b"non-runnable fixture")
            from VLA.training import prepare_smolvla
            cfg=prepare_smolvla.prepare(base,"local/vla_train",output/"train",root/"trainer",20000,4,recording_config=source)
            self.assertEqual(cfg["dataset"]["repo_id"],"local/vla_train")
            from VLA.training import prepare_policy
            from lerobot.policies.pi05.configuration_pi05 import PI05Config
            for policy in ("pi05","groot"):
                model=root/("dummy-"+policy)
                model.mkdir()
                config_value=draccus.encode(PI05Config(device="cpu"),PreTrainedConfig) if policy=="pi05" else {"model_type":"gr00t_n1_7"}
                (model/"config.json").write_text(json.dumps(config_value))
                (model/"model.safetensors").write_bytes(b"non-runnable test fixture")
                if policy=="pi05":
                    for name in ("policy_preprocessor.json","policy_postprocessor.json"):
                        (model/name).write_text('{"steps":[]}')
                else:
                    for name in ("processor_config.json","statistics.json"):
                        (model/name).write_text('{}')
                prepared=prepare_policy.prepare(policy,model,"1"*40,"local/vla_train",output/"train",
                                                root/("out-"+policy),source,20000,4,device="cpu")
                self.assertEqual(prepared["dataset"],cfg["dataset"])
            from VLA.adapters.g05.prepare_experiment import dataset_source
            for split in ("train","dev"):
                prepared=dataset_source({"repo_id":"local/vla_"+split,"root":str(output/split),
                                         "episode_map":str(output/"episode-map.json"),"split":split,
                                         "recording_config":str(source)})
                self.assertEqual(len(prepared["member_provenance"]),verified["counts"][split])
            # Exercise both group-based development isolation and the real packaged training contract.
            exercise_synthetic_package(self,output/"train",json.loads(source.read_text()))
            bundle=root/"datasets"/"synthetic-native-contract"
            signed=v3.read(bundle/"handover-contract.json")
            evidence=v3.read(bundle/"evidence/training.json")
            self.assertEqual(signed["protocol"],"handover-v3")
            self.assertEqual((evidence["training_episodes"],evidence["development_episodes"]),(8,6))
            raw=output/"mahua"
            extra=config(raw,"mahua",v3.TASKS["mahua"])
            extra.update(resume=True)
            extra["dataset"].update(repo_id="local/mahua",num_episodes=1,video=False)
            save(raw,extra,1)
            (review/"logs"/"mahua-third.log").write_text(terminal(extra,5,1))
            amended=v3.select(review,"mahua",3,[1],cwd=root,dev_end=5)
            self.assertEqual(amended["episodes"],{"train":[0,2,5],"dev":[3,4]})
            self.assertEqual(handover_training_identity(output/"train"),ident)
            revision=root/"datasets/vla-revision-02"
            new_manifest=v3.selections(review)
            with self.assertRaisesRegex(ValueError,"different reviewed membership"):
                v3.plan(new_manifest,review,output)
            for cmd in v3.plan(new_manifest,review,revision):
                proc=subprocess.run([sys.executable,"-m","lerobot.scripts.lerobot_edit_dataset",*cmd[1:]],
                                    capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr[-1500:])
            self.assertEqual(v3.verify(review,revision)["counts"],{"train":9,"dev":6})
            self.assertEqual(v3.plan(new_manifest,review,revision),[])
            (output/"train/meta/unreviewed.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed after export"):
                handover_training_identity(output/"train")


if __name__=="__main__":
    unittest.main()
