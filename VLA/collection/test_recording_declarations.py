"""Direct no-log collection and mixed logged/unlogged appends, using native dataset files."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from VLA.collection import handover_v3 as v3
from VLA.collection import recording_declaration as decl
from VLA.collection.test_native_recording import config, save, terminal
from VLA.evaluation.test_package_handover import exercise_synthetic_package
from VLA.training.preparation_common import handover_training_identity, dataset_contract


class OperatorDeclarationTests(unittest.TestCase):
    def test_three_native_sources_without_recording_logs_and_mixed_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp);review=home/"records/vla";output=home/"datasets/vla"
            cams=home/"cameras chosen.json"
            options={}
            for slug,task_id in v3.SNACKS.items():
                raw=home/("original "+slug)
                cfg=config(raw,slug,v3.TASKS[task_id])
                cfg["dataset"].update(repo_id="school/"+slug,video=False,num_episodes=3)
                save(raw,cfg,3)
                options[slug]=(raw,cfg)
                if slug=="mahua":
                    existing=home/"existing-recording.log"
                    existing.write_text(terminal(cfg,0,3),encoding="utf-8")
                    logged=v3.select(review,slug,2,[],[existing],cwd=home)
                    self.assertIn("recording_sessions",logged)
                    cfg["resume"]=True;cfg["dataset"]["num_episodes"]=1
                    save(raw,cfg,1)
                    with self.assertRaises(ValueError):
                        v3.select(review,slug,2,[],[existing],cwd=home,source_mode="logs")
            raw,cfg=options["mahua"]
            cams.write_text(json.dumps(cfg["robot"]["cameras"]))
            arms=[dict(id=cfg[k]["id"],port=cfg[k]["port"],calibration_dir=str(home/"cal")) for k in ("robot","teleop")]
            with self.assertRaisesRegex(ValueError,"degree units"):
                decl.settings(review,cams,*arms,use_degrees=False)
            declared=decl.settings(review,cams,*arms,use_degrees=True)
            for slug,(raw,cfg) in options.items():
                source=v3.select(review,slug,2,[],cwd=home,source_mode="declared",root=raw,repo_id=cfg["dataset"]["repo_id"])
                self.assertNotIn("recording_sessions",source)
                self.assertEqual(source["capture_evidence"]["settings"],declared)
                if slug!="mahua":
                    saved=v3.read(source["recording_config"])
                    self.assertEqual(saved["_source"],decl.KIND)
                    self.assertNotIn("resume",saved)
                    self.assertNotIn("push_to_hub",saved["dataset"])
            with self.assertRaisesRegex(ValueError,"does not match this snack"):
                v3.select(review,"nangua",2,[],cwd=home,source_mode="declared",root=options["guoren"][0],repo_id="school/nangua")
            manifest=v3.selections(review)
            for command in v3.plan(manifest,review,output):
                proc=subprocess.run([sys.executable,"-m","lerobot.scripts.lerobot_edit_dataset",*command[1:]],capture_output=True,text=True)
                self.assertEqual(proc.returncode,0,proc.stderr[-800:])
            self.assertEqual(v3.verify(review,output)["counts"],{"train":6,"dev":4})
            record=review/"nangua/recording.json"
            self.assertEqual(dataset_contract(output/"train",recording_config=record,repo_id="local/vla_train",
                                             require_provenance=True)["protocol"],"handover-v3")
            import draccus
            from lerobot.configs import PreTrainedConfig
            from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
            from VLA.training import prepare_smolvla
            pkg=home/"synthetic-base"
            pkg.mkdir()
            (pkg/"config.json").write_text(json.dumps(draccus.encode(SmolVLAConfig(device="cpu"),PreTrainedConfig)))
            (pkg/"model.safetensors").write_bytes(b"non-runnable test fixture")
            formal=prepare_smolvla.prepare(pkg,"local/vla_train",output/"train",home/"unused-training-output",20000,4,
                                           recording_config=record)
            self.assertEqual((formal["dataset"]["repo_id"],formal["dataset"]["root"]),("local/vla_train",str(output/"train")))
            self.assertTrue(formal["dataset"]["image_transforms"]["enable"])
            self.assertEqual(formal["dataset"]["image_transforms"]["tfs"]["affine"]["weight"],0.0)
            ident=handover_training_identity(output/"train")
            self.assertEqual(set(ident["recording_settings_sources"].values()),{decl.KIND})
            exercise_synthetic_package(self,output/"train",v3.read(record))
            signed=v3.read(output.parent/"synthetic-native-contract/evidence/training.json")
            self.assertEqual((signed["training_episodes"],signed["development_episodes"]),(6,4))
            self.assertEqual(signed["recording_settings_sources"],ident["recording_settings_sources"])
            Path(declared["path"]).write_text("{}")
            with self.assertRaisesRegex(ValueError,"declaration changed"):
                handover_training_identity(output/"train")
