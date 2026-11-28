"""End-to-end snack-bar-v1 single-collection protocol checks (CPU/synthetic only, no hardware)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import draccus
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

from VLA.adapters.g05.prepare_experiment import dataset_source
from VLA.collection import audit_dataset
from VLA.collection import handover_v3 as v3
from VLA.collection import recording_declaration as decl
from VLA.collection.test_native_recording import config, save
from VLA.evaluation import prepare_evaluation
from VLA.training import prepare_policy, prepare_rollout, prepare_smolvla, train
from VLA.training.preparation_common import dataset_contract, handover_training_identity


class SnackBarV1Tests(unittest.TestCase):
    def test_protocol_constants_and_canonical_instructions(self):
        spec = v3.SNACK_BAR_SPEC
        self.assertEqual(spec["id"], "snack-bar-v1")
        self.assertEqual(spec["training_repo_id"], "local/bar_train")
        self.assertEqual(spec["development_repo_id"], "local/bar_dev")
        self.assertEqual(spec["split_dirs"], {"train": "bar_train", "dev": "bar_dev"})
        self.assertEqual(spec["recording"]["episode_time_s"], 45)
        self.assertEqual(spec["recording"]["reset_time_s"], 30)
        self.assertEqual(spec["recording"]["first_invocation_saved_episodes_per_snack"], 50)
        self.assertIs(spec["recording"]["clear_tin_between_episodes"], False)
        self.assertEqual(
            v3.SNACK_BAR_TASKS,
            {
                "mahua": "把小麻花放进盒子里。",
                "pumpkin-seed-crisp": "把南瓜仁酥放进盒子里。",
                "macadamia-crisp": "把夏威夷果仁酥放进盒子里。",
            },
        )
        # Legacy handover tasks remain untouched for historical experiments.
        self.assertEqual(v3.TASKS["mahua"], "把小麻花递给我。")

    def test_single_collection_reuse_across_smolvla_pi05_groot_g05_and_eval(self):
        with tempfile.TemporaryDirectory(prefix="snack_bar_v1_") as folder:
            root = Path(folder)
            output = root / "datasets/vla"
            review = root / "records/vla"
            cal_f = root / "cal/follower"
            cal_l = root / "cal/leader"
            cal_f.mkdir(parents=True)
            cal_l.mkdir(parents=True)
            cams = {
                "top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0, "color_mode": "rgb"},
                "wrist": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0, "color_mode": "rgb"},
            }
            cams_file = root / "cameras.json"
            cams_file.write_text(json.dumps(cams), encoding="utf-8")
            decl.settings(
                review,
                cams_file,
                {"port": "/dev/ttyFOLLOWER", "id": "f1", "calibration_dir": str(cal_f)},
                {"port": "/dev/ttyLEADER", "id": "l1", "calibration_dir": str(cal_l)},
                use_degrees=True,
            )

            # Populate three bar_* raw datasets and select via both short aliases and bar_* names.
            aliases = [("mahua", "bar_mahua", "mahua"), ("bar_nangua", "bar_nangua", "pumpkin-seed-crisp"), ("guoren", "bar_guoren", "macadamia-crisp")]
            for cli_snack, canonical, task_id in aliases:
                raw = output / canonical
                cfg = config(raw, canonical, v3.SNACK_BAR_TASKS[task_id])
                cfg["dataset"].update(repo_id="local/" + canonical, num_episodes=4, episode_time_s=45, reset_time_s=30, video=False)
                save(raw, cfg, 4)
                selected = v3.select(review, cli_snack, 2, [1] if canonical == "bar_mahua" else [], cwd=root, source_mode="declared", protocol="snack-bar-v1")
                self.assertEqual(selected["name"], canonical)
                self.assertEqual(selected["repo_id"], "local/" + canonical)

            # Mixing a legacy handover instruction into snack-bar-v1 must fail loudly.
            bad_raw = output / "bad_handover"
            bad_cfg = config(bad_raw, "bar_mahua", v3.TASKS["mahua"])
            bad_cfg["dataset"].update(repo_id="local/bar_mahua", num_episodes=2, video=False)
            save(bad_raw, bad_cfg, 2)
            with self.assertRaisesRegex(ValueError, "tasks.parquet"):
                v3.select(review, "bar_mahua", 1, [], cwd=root, source_mode="declared", root=bad_raw, protocol="snack-bar-v1")

            manifest = v3.selections(review, protocol="snack-bar-v1")
            cmds = v3.plan(manifest, review, output)
            self.assertEqual(len(cmds), 5)
            self.assertTrue(any("--new_repo_id=local/bar_train" in cmd for cmd in cmds))
            self.assertTrue(any("--new_repo_id=local/bar_dev" in cmd for cmd in cmds))
            for cmd in cmds:
                proc = subprocess.run([sys.executable, "-m", "lerobot.scripts.lerobot_edit_dataset", *cmd[1:]], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])

            verified = v3.verify(review, output, protocol="snack-bar-v1")
            self.assertEqual(verified["recordingProtocol"], "snack-bar-v1")
            self.assertEqual(verified["counts"], {"train": 5, "dev": 6})

            bar_train = output / "bar_train"
            bar_dev = output / "bar_dev"
            source = review / "bar_mahua/recording.json"

            contract = dataset_contract(bar_train, recording_config=source, repo_id="local/bar_train", require_provenance=True)
            self.assertEqual(contract["protocol"], "snack-bar-v1")
            ident = handover_training_identity(bar_train)
            self.assertEqual(ident["protocol"], "snack-bar-v1")
            self.assertEqual((ident["training_episodes"], ident["development_episodes"]), (5, 6))
            with self.assertRaisesRegex(ValueError, "train partition"):
                handover_training_identity(bar_dev)

            # Reuse identical bar_train export across SmolVLA, pi0.5, GR00T N1.7, and G0.5.
            smol_base = root / "base-smolvla"
            smol_base.mkdir()
            smol_cfg_obj = SmolVLAConfig(device="cpu")
            (smol_base / "config.json").write_text(json.dumps(draccus.encode(smol_cfg_obj, PreTrainedConfig)), encoding="utf-8")
            (smol_base / "model.safetensors").write_bytes(b"synthetic")
            smol_train = prepare_smolvla.prepare(smol_base, "local/bar_train", bar_train, root / "out-smolvla", 20000, 4, recording_config=source)
            self.assertEqual(smol_train["dataset"]["repo_id"], "local/bar_train")
            self.assertTrue(smol_train["dataset"]["image_transforms"]["enable"])
            self.assertEqual(smol_train["dataset"]["image_transforms"]["tfs"]["affine"]["weight"], 0.0)

            for policy in ("pi05", "groot"):
                model_dir = root / f"base-{policy}"
                model_dir.mkdir()
                cfg_val = draccus.encode(PI05Config(device="cpu"), PreTrainedConfig) if policy == "pi05" else {"model_type": "gr00t_n1_7"}
                (model_dir / "config.json").write_text(json.dumps(cfg_val), encoding="utf-8")
                (model_dir / "model.safetensors").write_bytes(b"synthetic")
                if policy == "pi05":
                    for fname in ("policy_preprocessor.json", "policy_postprocessor.json"):
                        (model_dir / fname).write_text('{"steps":[]}', encoding="utf-8")
                else:
                    for fname in ("processor_config.json", "statistics.json"):
                        (model_dir / fname).write_text("{}", encoding="utf-8")
                prepared = prepare_policy.prepare(policy, model_dir, "a" * 40, "local/bar_train", bar_train, root / f"out-{policy}", source, 20000, 4, device="cpu")
                self.assertEqual(prepared["dataset"], smol_train["dataset"])

            for split in ("train", "dev"):
                g05_src = dataset_source({
                    "repo_id": f"local/bar_{split}",
                    "root": str(output / f"bar_{split}"),
                    "episode_map": str(output / "episode-map.json"),
                    "split": split,
                    "recording_config": str(source),
                })
                self.assertEqual(len(g05_src["member_provenance"]), verified["counts"][split])

            # Rollout + snack_bar_v1 evaluation plan reuse.
            ckpt = root / "trained-pi05"
            ckpt.mkdir()
            pi_cfg = prepare_policy.prepare("pi05", root / "base-pi05", "a" * 40, "local/bar_train", bar_train, root / "out-pi05-eval", source, 50, 4, device="cpu")["policy"]
            (ckpt / "config.json").write_text(json.dumps(pi_cfg), encoding="utf-8")
            (ckpt / "model.safetensors").write_bytes(b"synthetic")
            for fname in ("policy_preprocessor.json", "policy_postprocessor.json"):
                (ckpt / fname).write_text('{"steps":[]}', encoding="utf-8")
            rollout_cfg = prepare_rollout.prepare(ckpt, source, bar_train, "local/bar_train", 45, device="cpu")
            self.assertEqual(rollout_cfg["task"], "把小麻花放进盒子里。")
            rollout_path = root / "rollout-pi05.json"
            rollout_path.write_text(json.dumps(rollout_cfg, ensure_ascii=False), encoding="utf-8")
            frozen, rows = prepare_evaluation.freeze_plan({
                "schema_version": 1,
                "protocol": "snack_bar_v1",
                "max_duration_s": 45,
                "scene_protocol": "30x24cm mat, 6 bags free placement, non-empty tin box",
                "models": [{"name": "pi05-bar", "checkpoint": str(ckpt), "execution_config": str(rollout_path)}],
            })
            self.assertEqual(frozen["trials_per_model"], 48)
            self.assertEqual(len(rows), 48)
            self.assertEqual({r["task"] for r in rows}, set(v3.SNACK_BAR_TASKS.values()))
            self.assertIn("protocol_sha256", frozen)
            self.assertIn("plan_sha256", frozen)
            summary = prepare_evaluation.summarize(frozen, rows)
            self.assertEqual(len(summary["groups"]), 3)

            # train.py must recognize local/bar_train for receipt & local SmolVLM2 tokenizer override.
            self.assertIn("local/bar_train", train.COURSE_TRAIN_REPO_IDS)

            # Template snack_bar_v1.example.json must match protocol contract.
            tpl_path = Path(__file__).resolve().parents[1] / "evaluation/templates/snack_bar_v1.example.json"
            tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
            self.assertEqual(tpl["protocol"], "snack_bar_v1")
            self.assertEqual(tpl["max_duration_s"], 45)
            self.assertEqual([m["name"] for m in tpl["models"]], ["SmolVLA", "pi05", "GR00T-N1.7"])

            # Pure-CPU pre-training audit script checks schema, tasks, Rest ratio, wrist_roll.
            audit_res = audit_dataset.audit_dataset(bar_train, protocol="snack-bar-v1")
            self.assertEqual(audit_res["gates"]["4_schema_and_tasks"]["status"], "PASS")
            self.assertEqual(audit_res["gates"]["4_schema_and_tasks"]["total_episodes"], 5)
            bad_proto = audit_dataset.audit_dataset(bar_train, protocol="handover-v3")
            self.assertEqual(bad_proto["gates"]["4_schema_and_tasks"]["status"], "FAIL")

            # Tampering after verify must still fail loudly.
            (bar_train / "meta/tamper.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after export"):
                handover_training_identity(bar_train)


if __name__ == "__main__":
    unittest.main()
