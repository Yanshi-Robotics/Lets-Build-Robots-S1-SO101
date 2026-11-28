"""End-to-end dual-snack-sorting-v1 (Sort 3-task + Dual 6-task) & 7 circuit-breaker tests (CPU/synthetic only)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import draccus
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.io_utils import load_tasks
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

from VLA.adapters.g05.prepare_experiment import dataset_source
from VLA.collection import audit_dataset, recompute_global_quantiles, record_config, relabel_dual_tasks, verify_merge
from VLA.collection import handover_v3 as v3
from VLA.collection import recording_declaration as decl
from VLA.collection.test_native_recording import config, save
from VLA.evaluation import prepare_evaluation
from VLA.training import prepare_policy, prepare_rollout, prepare_smolvla, train
from VLA.training.preparation_common import dataset_contract, handover_training_identity


class DualSnackSortingV1Tests(unittest.TestCase):
    def test_protocol_constants_and_locked_english_instructions(self):
        self.assertEqual(v3.DUAL_SORT_ONLY_SPEC["id"], "dual-snack-sorting-sort-v1")
        self.assertEqual(v3.DUAL_SORT_ONLY_SPEC["codebase_version"], "v3.0")
        self.assertEqual(v3.DUAL_SORT_ONLY_SPEC["min_distinct_tasks"], 3)
        self.assertIs(v3.DUAL_SORT_ONLY_SPEC["require_distinct_branch_tasks"], True)
        self.assertEqual(v3.DUAL_SORT_ONLY_SPEC["split_dirs"], {"train": "sort_train", "dev": "sort_dev"})
        self.assertIs(v3.DUAL_SORT_ONLY_SPEC["recording"]["display_data"], False)

        self.assertEqual(v3.DUAL_SPEC["id"], "dual-snack-sorting-v1")
        self.assertEqual(v3.DUAL_SPEC["codebase_version"], "v3.0")
        self.assertEqual(v3.DUAL_SPEC["min_distinct_tasks"], 6)
        self.assertIs(v3.DUAL_SPEC["require_distinct_branch_tasks"], True)
        self.assertEqual(v3.DUAL_SPEC["split_dirs"], {"train": "dual_train", "dev": "dual_dev"})
        self.assertEqual(v3.DUAL_SPEC["recording"]["total_mvp_episodes"], 180)
        self.assertIs(v3.DUAL_SPEC["bench_layout"]["clear_black_zone_between_episodes"], True)
        self.assertIs(v3.DUAL_SPEC["bench_layout"]["tabletop_corner_markers"], False)

        expected = {
            "sort_mahua": "Put the yellow twist snack into the right box.",
            "sort_nangua": "Put the pumpkin seed crisp into the middle box.",
            "sort_guoren": "Put the brown macadamia snack into the left box.",
            "serve_mahua": "Pick up the yellow twist snack from the right box.",
            "serve_nangua": "Pick up the pumpkin seed crisp from the middle box.",
            "serve_guoren": "Pick up the brown macadamia snack from the left box.",
        }
        self.assertEqual(v3.DUAL_TASKS, expected)
        self.assertEqual(len(set(v3.DUAL_TASKS.values())), 6)

    def test_gate1_sort_3task_gate2_dual_6task_audit_quantiles_relabel_eval_and_circuit_breakers(self):
        with tempfile.TemporaryDirectory(prefix="dual_snack_sorting_") as folder:
            root = Path(folder)
            raw_parent = root / "datasets/vla/dual_sorting"
            review = root / "records/dual_sorting"
            cal_f = root / "cal/follower"
            cal_l = root / "cal/leader"
            cal_f.mkdir(parents=True)
            cal_l.mkdir(parents=True)
            cams = {
                "top": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0, "color_mode": "rgb"},
                "wrist": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 180, "color_mode": "rgb"},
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

            # Breaker 1: record_config supports dual-snack-sorting-* & rejects collapsed unified prompt
            rc_args = Namespace(
                cameras=cams_file,
                follower_port="/dev/ttyFOLLOWER",
                leader_port="/dev/ttyLEADER",
                follower_id="f1",
                leader_id="l1",
                follower_calibration=cal_f,
                leader_calibration=cal_l,
                repo_id="local/sort_mahua",
                root=root / "fresh_sort_mahua",
                episodes=30,
                episode_seconds=30,
                reset_seconds=15,
                resume=False,
                use_degrees=True,
                protocol="dual-snack-sorting-sort-v1",
                snack="sort_mahua",
                diagnostic=False,
            )
            rc_cfg = record_config.build(rc_args)
            self.assertEqual(rc_cfg["dataset"]["single_task"], "Put the yellow twist snack into the right box.")
            bad_rc = json.loads(json.dumps(rc_cfg))
            bad_rc["dataset"]["single_task"] = "Put the snack on the mat into its matching box."
            with self.assertRaisesRegex(ValueError, "distinct course instructions"):
                record_config.validate_recording_config(bad_rc)

            # Create all 6 raw datasets (6 distinct English Scheme A instructions)
            branches = ("sort_mahua", "sort_nangua", "sort_guoren", "serve_mahua", "serve_nangua", "serve_guoren")
            for branch in branches:
                raw = raw_parent / branch
                cfg = config(raw, branch, v3.DUAL_TASKS[branch])
                cfg["robot"]["cameras"]["wrist"]["rotation"] = 180
                cfg["dataset"].update(repo_id="local/" + branch, num_episodes=4, episode_time_s=30, reset_time_s=15, video=False)
                save(raw, cfg, 4)

            # Gate 1: sort-only 3-branch select, plan, merge, verify (MUST preserve 3 distinct tasks!)
            for branch in ("sort_mahua", "sort_nangua", "sort_guoren"):
                v3.select(review, branch, 2, [], cwd=root, source_mode="declared", protocol="dual-snack-sorting-sort-v1")
            sort_manifest = v3.selections(review, protocol="dual-snack-sorting-sort-v1")
            sort_out = root / "smolvla-and-groot"
            sort_cmds = v3.plan(sort_manifest, review, sort_out)
            self.assertEqual(len(sort_cmds), 5)
            for cmd in sort_cmds:
                proc = subprocess.run([sys.executable, "-m", "lerobot.scripts.lerobot_edit_dataset", *cmd[1:]], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
            sort_verified = v3.verify(review, sort_out, protocol="dual-snack-sorting-sort-v1")
            self.assertEqual(sort_verified["recordingProtocol"], "dual-snack-sorting-sort-v1")
            self.assertEqual(sort_verified["counts"], {"train": 6, "dev": 6})
            self.assertEqual(sort_verified["distinctTaskCount"], 3)
            sort_train = sort_out / "sort_train"
            sort_tasks = load_tasks(sort_train)
            self.assertEqual(
                set(sort_tasks.index),
                {
                    "Put the yellow twist snack into the right box.",
                    "Put the pumpkin seed crisp into the middle box.",
                    "Put the brown macadamia snack into the left box.",
                },
            )

            # Gate 2: add the 3 serve branches and verify 6-branch dual merge (6 distinct tasks!)
            for branch in ("serve_mahua", "serve_nangua", "serve_guoren"):
                v3.select(review, branch, 2, [], cwd=root, source_mode="declared", protocol="dual-snack-sorting-v1")
            dual_manifest = v3.selections(review, protocol="dual-snack-sorting-v1")
            dual_out = root / "out_dual"
            dual_cmds = v3.plan(dual_manifest, review, dual_out)
            self.assertEqual(len(dual_cmds), 8)
            for cmd in dual_cmds:
                proc = subprocess.run([sys.executable, "-m", "lerobot.scripts.lerobot_edit_dataset", *cmd[1:]], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
            dual_verified = v3.verify(review, dual_out, protocol="dual-snack-sorting-v1")
            self.assertEqual(dual_verified["recordingProtocol"], "dual-snack-sorting-v1")
            self.assertEqual(dual_verified["counts"], {"train": 12, "dev": 12})
            self.assertEqual(dual_verified["distinctTaskCount"], 6)

            dual_train = dual_out / "dual_train"
            dual_tasks = load_tasks(dual_train)
            self.assertEqual(set(dual_tasks.index), set(v3.DUAL_TASKS.values()))

            # Provenance + training identity + isolated pi05/ quantile copy lineage + G0.5 check
            source = review / "sort_mahua/recording.json"
            contract = dataset_contract(dual_train, recording_config=source, repo_id="local/dual_train", require_provenance=True)
            self.assertEqual(contract["protocol"], "dual-snack-sorting-v1")
            self.assertEqual(contract["total_tasks"], 6)
            self.assertEqual(contract["codebase_version"], "v3.0")
            ident = handover_training_identity(dual_train)
            self.assertEqual(ident["protocol"], "dual-snack-sorting-v1")
            self.assertEqual(ident["total_tasks"], 6)
            self.assertEqual((ident["training_episodes"], ident["development_episodes"]), (12, 12))
            g05_src = dataset_source({
                "root": str(dual_train),
                "repo_id": "local/dual_train",
                "episode_map": str(dual_out / "episode-map.json"),
                "split": "train",
                "recording_config": str(source),
            })
            self.assertEqual(len(g05_src["member_provenance"]), 12)

            # Isolated pi05/ sort_train copy resolves lineage back to smolvla-and-groot/
            pi05_sort_dir = root / "pi05/sort_train"
            q_receipt = recompute_global_quantiles.recompute_global_quantiles(sort_train, out_root=pi05_sort_dir)
            self.assertTrue((pi05_sort_dir / "meta/global_quantiles_patch.json").is_file())
            self.assertEqual(q_receipt["codebase_version"], "v3.0")
            pi05_contract = dataset_contract(
                pi05_sort_dir,
                recording_config=source,
                statistics=("mean", "std", "q01", "q99"),
                require_provenance=True,
                repo_id="local/sort_train",
            )
            self.assertEqual(pi05_contract["total_tasks"], 3)
            self.assertIsNotNone(pi05_contract["quantile_patch"])
            pi05_ident = handover_training_identity(pi05_sort_dir)
            self.assertTrue(pi05_ident["quantile_patched"])
            self.assertEqual(pi05_ident["total_tasks"], 3)

            # Audit gates check (schema, lead-in idle, Serve:Sort 50/50 + 3+3 balance, exact mean/std)
            audit_res = audit_dataset.audit_dataset(dual_train, protocol="dual-snack-sorting-v1", target_policy="smolvla-and-groot")
            self.assertEqual(audit_res["gates"]["4_schema_and_tasks"]["status"], "PASS")
            self.assertEqual(audit_res["gates"]["4_schema_and_tasks"]["total_tasks"], 6)
            self.assertEqual(audit_res["gates"]["5_coverage_and_balance"]["status"], "PASS")
            self.assertEqual(audit_res["gates"]["5b_branch_frame_balance"]["status"], "PASS")
            self.assertAlmostEqual(audit_res["gates"]["5b_branch_frame_balance"]["serve_frame_ratio"], 0.5, places=3)
            self.assertNotEqual(audit_res["gates"]["6_quantile_and_extreme_drift"]["status"], "FAIL")
            self.assertEqual(audit_res["gates"]["6_quantile_and_extreme_drift"]["features"]["action"]["max_mean_diff"], 0.0)
            pi05_audit = audit_dataset.audit_dataset(pi05_sort_dir, protocol="dual-snack-sorting-sort-v1", target_policy="pi05")
            self.assertEqual(pi05_audit["gates"]["6_quantile_and_extreme_drift"]["status"], "PASS")

            # Breaker 5a: Stale stats drift (mean > 1.0 deg / wrong count) triggers Gate 6 FAIL
            stale_copy = root / "dual_train_stale_stats"
            shutil.copytree(dual_train, stale_copy)
            stale_stats_path = stale_copy / "meta/stats.json"
            stale_stats = json.loads(stale_stats_path.read_text(encoding="utf-8"))
            stale_stats["action"]["mean"][0] = float(stale_stats["action"]["mean"][0]) + 7.74
            stale_stats["action"]["count"] = [99999]
            stale_stats_path.write_text(json.dumps(stale_stats, indent=2), encoding="utf-8")
            stale_audit = audit_dataset.audit_dataset(stale_copy, protocol="dual-snack-sorting-v1")
            self.assertEqual(stale_audit["gates"]["6_quantile_and_extreme_drift"]["status"], "FAIL")

            # Recompute fixes both stale mean/count AND shrunk q01/q99!
            fixed_copy = root / "dual_train_pi05_fixed"
            receipt = recompute_global_quantiles.recompute_global_quantiles(stale_copy, out_root=fixed_copy)
            self.assertLessEqual(receipt["features"]["action"]["after_max_oob_pct"], 5.0)
            fixed_audit = audit_dataset.audit_dataset(fixed_copy, protocol="dual-snack-sorting-v1")
            self.assertEqual(fixed_audit["gates"]["6_quantile_and_extreme_drift"]["status"], "PASS")

            # Breaker 2: relabel_dual_tasks in-place preserves data/*.parquet bytes & refuses merged multi-task dataset
            single_copy = root / "single_sort_mahua"
            shutil.copytree(raw_parent / "sort_mahua", single_copy)
            data_before = {
                p.relative_to(single_copy).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((single_copy / "data").rglob("*.parquet"))
            }
            r_zh = relabel_dual_tasks.relabel_single_branch(single_copy, None, "sort_mahua", "zh_unified", in_place=True)
            self.assertEqual(r_zh["new_task"], "把桌上的零食放回对应的盒子里。")
            self.assertFalse(r_zh["data_parquet_modified"])
            r_en = relabel_dual_tasks.relabel_single_branch(single_copy, None, "sort_mahua", "en_explicit", in_place=True)
            self.assertEqual(r_en["new_task"], "Put the yellow twist snack into the right box.")
            data_after = {
                p.relative_to(single_copy).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((single_copy / "data").rglob("*.parquet"))
            }
            self.assertEqual(data_before, data_after)
            with self.assertRaisesRegex(ValueError, "merged export directory|multi-task"):
                relabel_dual_tasks.relabel_single_branch(sort_train, None, "sort_mahua", "en_unified", in_place=True)

            # Breaker 3: handover_v3.check_sources rejects duplicate single_task across branches
            collapsed_manifest = json.loads(json.dumps(sort_manifest))
            bad_cfg_path = root / "collapsed_rec.json"
            c0 = json.loads(Path(collapsed_manifest["sources"][0]["recording_config"]).read_text(encoding="utf-8"))
            c1 = json.loads(Path(collapsed_manifest["sources"][1]["recording_config"]).read_text(encoding="utf-8"))
            c1["dataset"]["single_task"] = c0["dataset"]["single_task"]
            bad_cfg_path.write_text(json.dumps(c1), encoding="utf-8")
            collapsed_manifest["sources"][1]["recording_config"] = str(bad_cfg_path)
            with self.assertRaises(ValueError):
                v3.check_sources(collapsed_manifest)

            # Build a simulated 1-task collapsed sort_train to verify Breakers 4, 5, 6, 7!
            collapsed_parent = root / "collapsed_export"
            shutil.copytree(sort_out, collapsed_parent)
            collapsed_train = collapsed_parent / "sort_train"
            unified_str = "Put the snack on the mat into its matching box."
            pd.DataFrame({"task_index": [0]}, index=pd.Index([unified_str], name="task")).to_parquet(
                collapsed_train / "meta/tasks.parquet"
            )
            c_info = json.loads((collapsed_train / "meta/info.json").read_text(encoding="utf-8"))
            c_info["total_tasks"] = 1
            (collapsed_train / "meta/info.json").write_text(json.dumps(c_info, indent=2), encoding="utf-8")
            for ep_f in sorted((collapsed_train / "meta/episodes").rglob("*.parquet")):
                t = pq.read_table(ep_f)
                t = t.set_column(
                    t.column_names.index("tasks"),
                    "tasks",
                    pa.array([[unified_str] for _ in range(t.num_rows)], type=t.schema.field("tasks").type),
                )
                pq.write_table(t, ep_f)
            for df_f in sorted((collapsed_train / "data").rglob("*.parquet")):
                t = pq.read_table(df_f)
                t = t.set_column(
                    t.column_names.index("task_index"),
                    "task_index",
                    pa.array([0] * t.num_rows, type=t.schema.field("task_index").type),
                )
                pq.write_table(t, df_f)

            # Breaker 4: verify_merge rejects collapsed total_tasks < min_distinct_tasks
            with self.assertRaisesRegex(ValueError, "TASK_COLLAPSE"):
                verify_merge.verify_merge(
                    {"sources": v3.grouped(sort_manifest)},
                    collapsed_parent,
                    v3.mapping(sort_manifest),
                    split_dirs={"train": "sort_train", "dev": "sort_dev"},
                    min_distinct_tasks=3,
                )

            # Breaker 5b: audit_dataset hard-FAILs collapsed dataset; ablation flag only downgrades to WARN (never PASS)
            collapsed_audit = audit_dataset.audit_dataset(collapsed_train, protocol="dual-snack-sorting-sort-v1")
            self.assertEqual(collapsed_audit["overall_status"], "FAIL")
            self.assertEqual(collapsed_audit["gates"]["4_schema_and_tasks"]["status"], "FAIL")
            self.assertTrue(any("TASK_COLLAPSE" in i for i in collapsed_audit["gates"]["4_schema_and_tasks"]["issues"]))
            ablation_audit = audit_dataset.audit_dataset(
                collapsed_train, protocol="dual-snack-sorting-sort-v1", allow_single_task_ablation=True
            )
            self.assertEqual(ablation_audit["gates"]["4_schema_and_tasks"]["status"], "WARN")
            self.assertNotEqual(ablation_audit["overall_status"], "PASS")

            # Breaker 5c: per-task steepest-grasp-close wrist_roll conflict (>120 deg) triggers Gate 3 FAIL
            bimodal_dir = root / "bimodal_wrist_roll"
            shutil.copytree(sort_train, bimodal_dir)
            for df_f in sorted((bimodal_dir / "data").rglob("*.parquet")):
                tbl = pq.read_table(df_f)
                rows_ep = tbl["episode_index"].to_pylist()
                rows_ti = tbl["task_index"].to_pylist()
                # Expand each episode to 12 frames with gripper opening->closing and opposite wrist_roll (-70 vs +80)
                new_ep, new_fi, new_idx, new_ti, new_ts, new_st, new_ac = [], [], [], [], [], [], []
                seen_eps = sorted(set(rows_ep))
                g_idx = 0
                for ep in seen_eps:
                    ti = rows_ti[rows_ep.index(ep)]
                    wr_val = -90.0 if ep % 2 == 0 else 90.0
                    for fi in range(12):
                        grip = 30.0 if fi < 5 else 2.0
                        vec = [float(fi) * 2.0, 10.0, 20.0, 5.0, wr_val, grip]
                        new_ep.append(ep)
                        new_fi.append(fi)
                        new_idx.append(g_idx)
                        new_ti.append(ti)
                        new_ts.append(fi / 30.0)
                        new_st.append(vec)
                        new_ac.append(vec)
                        g_idx += 1
                new_tbl = pa.table({
                    "episode_index": pa.array(new_ep, type=pa.int64()),
                    "frame_index": pa.array(new_fi, type=pa.int64()),
                    "index": pa.array(new_idx, type=pa.int64()),
                    "task_index": pa.array(new_ti, type=pa.int64()),
                    "timestamp": pa.array(new_ts, type=pa.float32()),
                    "observation.state": pa.array(new_st, type=pa.list_(pa.float32(), 6)),
                    "action": pa.array(new_ac, type=pa.list_(pa.float32(), 6)),
                })
                pq.write_table(new_tbl, df_f)
            bimodal_audit = audit_dataset.audit_dataset(bimodal_dir, protocol="dual-snack-sorting-sort-v1")
            self.assertEqual(bimodal_audit["gates"]["3_wrist_roll_unimodality"]["status"], "FAIL")
            self.assertGreater(bimodal_audit["gates"]["3_wrist_roll_unimodality"]["p05_to_p95_span_deg"], 120.0)

            # Breaker 6: dataset_contract & train.preflight_training_config reject collapsed sort_train
            with self.assertRaisesRegex(ValueError, "TASK_COLLAPSE"):
                dataset_contract(collapsed_train, recording_config=source, repo_id="local/sort_train", require_provenance=True)

            # Breaker 7: train.py pre-CUDA preflight blocks collapsed dataset regardless of repo_id!
            with self.assertRaisesRegex(ValueError, "PRE-FLIGHT BLOCKED.*TASK_COLLAPSE"):
                train.preflight_training_config({
                    "dataset": {"repo_id": "custom/any_repo_name", "root": str(collapsed_train)},
                    "policy": {"type": "smolvla", "scheduler_decay_steps": 20000},
                    "steps": 20000,
                    "batch_size": 64,
                })

            # Verify SmolVLA prep (scheduler sync + under-training guard) + pi05/groot + rollout --task + 60-trial eval
            smol_base = root / "base-smolvla"
            smol_base.mkdir()
            smol_cfg_obj = SmolVLAConfig(device="cpu")
            (smol_base / "config.json").write_text(json.dumps(draccus.encode(smol_cfg_obj, PreTrainedConfig)), encoding="utf-8")
            (smol_base / "model.safetensors").write_bytes(b"synthetic")
            vlm = root / "vlm"
            vlm.mkdir()
            for fname in ("config.json", "tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"):
                (vlm / fname).write_text("{}", encoding="utf-8")
            (vlm / "model.safetensors").write_bytes(b"vlm")

            smol_cfg = prepare_smolvla.prepare(
                smol_base, "local/dual_train", dual_train, root / "runs/smol", steps=40000, batch=32, recording_config=source, vlm=vlm, save_freq=5000
            )
            self.assertEqual(smol_cfg["dataset"]["repo_id"], "local/dual_train")
            self.assertEqual(smol_cfg["policy"]["scheduler_decay_steps"], 40000)
            self.assertEqual(smol_cfg["policy"]["scheduler_warmup_steps"], 1500)
            self.assertEqual(smol_cfg["save_freq"], 5000)
            self.assertEqual(smol_cfg["dataset"]["image_transforms"]["tfs"]["affine"]["weight"], 0.0)

            # Under-training circuit breaker (< 20 epochs on real frame count)
            big_frame_parent = root / "big_frame_export"
            shutil.copytree(sort_out, big_frame_parent)
            big_train = big_frame_parent / "sort_train"
            bf_info = json.loads((big_train / "meta/info.json").read_text(encoding="utf-8"))
            bf_info["total_frames"] = 20000
            (big_train / "meta/info.json").write_text(json.dumps(bf_info, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Under-trained"):
                prepare_smolvla.prepare(smol_base, "local/sort_train", big_train, root / "runs/under", steps=20000, batch=8)

            # Preflight receipt on valid 3-task config passes cleanly
            valid_receipt = train.preflight_training_config(smol_cfg)
            self.assertEqual(valid_receipt["total_tasks"], 6)
            receipt_text = train.format_tensor_receipt(valid_receipt)
            self.assertIn("MODEL-FACING TENSOR RECEIPT", receipt_text)

            # pi05 prepare sets bfloat16 & scheduler_decay_steps == steps on isolated pi05/sort_train
            pi_base = root / "base-pi05"
            pi_base.mkdir()
            (pi_base / "config.json").write_text(json.dumps(draccus.encode(PI05Config(device="cpu"), PreTrainedConfig)), encoding="utf-8")
            (pi_base / "model.safetensors").write_bytes(b"synthetic")
            for fname in ("policy_preprocessor.json", "policy_postprocessor.json"):
                (pi_base / fname).write_text('{"steps":[]}', encoding="utf-8")
            pi_cfg = prepare_policy.prepare(
                "pi05", pi_base, "a" * 40, "local/sort_train", pi05_sort_dir, root / "runs/pi05", source, steps=15000, batch=32, device="cpu", save_freq=2500
            )
            self.assertEqual(pi_cfg["policy"]["dtype"], "bfloat16")
            self.assertEqual(pi_cfg["policy"]["scheduler_decay_steps"], 15000)
            self.assertEqual(pi_cfg["save_freq"], 2500)

            pkg = root / "pkg-smolvla"
            pkg.mkdir()
            (pkg / "config.json").write_text(json.dumps(smol_cfg["policy"]), encoding="utf-8")
            (pkg / "model.safetensors").write_bytes(b"weights")
            (pkg / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"registry_name": "tokenizer_processor", "config": {"tokenizer_name": str(vlm)}}]}), encoding="utf-8")
            (pkg / "policy_postprocessor.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
            roll_cfg = prepare_rollout.prepare(
                pkg, source, dual_train, "local/dual_train", 30, device="cpu", task="Put the pumpkin seed crisp into the middle box."
            )
            self.assertEqual(roll_cfg["task"], "Put the pumpkin seed crisp into the middle box.")
            with self.assertRaisesRegex(ValueError, "absent from training dataset"):
                prepare_rollout.prepare(pkg, source, dual_train, "local/dual_train", 30, device="cpu", task="Nonexistent task.")

            roll_path = root / "rollout-dual.json"
            roll_path.write_text(json.dumps(roll_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            eval_plan = {
                "schema_version": 1,
                "protocol": "dual_snack_sorting_v1",
                "max_duration_s": 30,
                "scene_protocol": "Dual Snack Sorting 60-trial benchmark",
                "models": [{"name": "smolvla-dual", "checkpoint": str(pkg), "execution_config": str(roll_path)}],
            }
            frozen, rows = prepare_evaluation.freeze_plan(eval_plan)
            self.assertEqual(frozen["trials_per_model"], 60)
            self.assertEqual(len(rows), 60)
            self.assertEqual(len({r["task"] for r in rows}), 6)
            self.assertEqual(sum(1 for r in rows if r["condition"] == "serve_normal"), 24)
            self.assertEqual(sum(1 for r in rows if r["condition"] == "sort_normal"), 24)
            self.assertEqual(sum(1 for r in rows if r["condition"].startswith("cross_bench_")), 12)

            tpl_path = Path(__file__).resolve().parents[1] / "evaluation/templates/dual_snack_sorting_v1.example.json"
            tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
            self.assertEqual(tpl["protocol"], "dual_snack_sorting_v1")


if __name__ == "__main__":
    unittest.main()
