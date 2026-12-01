"""Pure-CPU verification suite for `vla_sorting_v2_serial_colab.ipynb` & its generator."""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_sorting_v2_notebook as mod


class TestSortingV2Notebook(TestCase):
    def test_generated_notebook_ast_embedded_sha256_and_all_v2_safeguards(self):
        nb = mod.build_notebook_dict()
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 6)
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")

        code_sources: list[str] = []
        for idx, cell in enumerate(nb["cells"][1:], start=1):
            self.assertEqual(cell["cell_type"], "code")
            src = "".join(cell["source"])
            # Every code cell must parse cleanly as valid Python AST.
            ast.parse(src, filename=f"cell_{idx}.py")
            code_sources.append(src)

        full_text = "\n".join("".join(c["source"]) for c in nb["cells"])

        # Zero private /home/ paths or leaked credentials anywhere in the notebook.
        self.assertNotIn("/home/", full_text)
        self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{20,}\b", full_text))
        self.assertIsNone(re.search(r"\b(?:ghp_|github_pat_|sk-)[A-Za-z0-9_-]{20,}\b", full_text))

        # Required V2 invariants across cells.
        self.assertIn("HF_XET_HIGH_PERFORMANCE", full_text)
        self.assertIn("upload_idle_sec: float = 1800.0", full_text)
        self.assertIn("diverge_step: int = 3000", full_text)
        self.assertIn("scheduler_state.json", full_text)
        self.assertIn("--dataset.return_uint8=true", full_text)
        self.assertNotIn("image_transforms.return_uint8", full_text)
        self.assertIn("MIN_V2_TRAIN_EPISODES = 96", full_text)
        self.assertIn("MIN_V2_DEV_EPISODES = 24", full_text)
        self.assertIn('OUTPUT_HF_NAMESPACE = "<your-hf-user>"', full_text)
        self.assertIn("PRIVATE_OUTPUT_REPO = False", full_text)
        self.assertIn('DRIVE_RUN_SUBDIR = "so101_vla_colab/v2_serial_run"', full_text)
        self.assertIn("validate_output_repo_namespace(", full_text)
        self.assertNotIn("yanshi_vla_colab", full_text)
        self.assertNotIn("so101-smolvla-sort-en3-v2-96ep-20261130", full_text)
        self.assertNotIn("so101-pi05-sort-en3-v2-96ep-20261130", full_text)
        self.assertNotIn("so101-groot-sort-en3-v2-96ep-20261130", full_text)
        self.assertIn("PI05_MODE = \"full_ft_32\"", full_text)
        self.assertIn("SMOLVLA_BS = 128", full_text)
        self.assertIn("SMOLVLA_STEPS = 25000", full_text)
        self.assertIn("PI05_BS = 32", full_text)
        self.assertIn("PI05_STEPS = 30000", full_text)
        self.assertIn("GROOT_BS = 64", full_text)
        self.assertIn("GROOT_STEPS = 25000", full_text)
        self.assertIn("nvidia/Cosmos-Reason2-2B", full_text)
        self.assertIn("google/paligemma-3b-pt-224", full_text)
        self.assertIn("nvidia/GR00T-N1.7-3B", full_text)
        self.assertIn("runtime.unassign()", full_text)
        self.assertIn("--stream-hub-tags", full_text)
        self.assertIn("--check-bf16-parity", full_text)
        self.assertIn('--exclude "checkpoints/*"', full_text)
        self.assertNotIn("lerobot-record", full_text)

        # Verify embedded scripts unpack to EXACT byte-for-byte repo canonical scripts.
        ns: dict = {}
        cell3_ast = ast.parse(code_sources[2])
        for node in cell3_ast.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in {"EMBEDDED_SCRIPTS_B64", "EMBEDDED_SCRIPTS_SHA256", "STEP_RE"}:
                        exec(compile(ast.Module(body=[node], type_ignores=[]), "<cell3>", "exec"), {"re": re}, ns)

        self.assertEqual(set(ns["EMBEDDED_SCRIPTS_B64"].keys()), set(mod.EMBEDDED_SOURCES.keys()))
        for name, canonical_path in mod.EMBEDDED_SOURCES.items():
            raw = gzip.decompress(base64.b64decode(ns["EMBEDDED_SCRIPTS_B64"][name].encode("ascii")))
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(digest, ns["EMBEDDED_SCRIPTS_SHA256"][name])
            self.assertEqual(raw, canonical_path.read_bytes(), f"Embedded {name} drifted from canonical source")

        # Verify STEP_RE matches real LeRobot 0.6.1 log lines (including `1.2k` shorthand).
        step_re = ns["STEP_RE"]
        m1 = step_re.search("INFO 2026-11-30 step:200 smpl:6K ep:0.22 epch:0.22 loss:0.142 grdn:1.832 lr:2.5e-05 updt_s:0.421 data_s:0.015")
        self.assertIsNotNone(m1)
        self.assertEqual(m1.group("step"), "200")
        self.assertEqual(m1.group("loss"), "0.142")
        self.assertEqual(m1.group("grdn"), "1.832")
        m2 = step_re.search("step:12.5k loss:0.018 grdn:0.55 lr:1.1e-05 updt_s:0.50 data_s:0.02")
        self.assertIsNotNone(m2)
        self.assertEqual(m2.group("step"), "12.5k")

    def test_cell3_diskguard_v3_and_curve_parser_behavior(self):
        nb = mod.build_notebook_dict()
        cell3_src = "".join(nb["cells"][3]["source"])
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            drive_dir = work_dir / "drive"
            drive_dir.mkdir()
            # Execute Cell 3 inside an isolated namespace using temp WORK_DIR / DRIVE_ROOT
            ns = {
                "WORK_DIR": work_dir,
                "DRIVE_ROOT": drive_dir,
                "ARTIFACTS_DIR": drive_dir / "artifacts",
                "HF_CACHE_DIR": work_dir / "hf_cache",
                "MAX_LOCAL_CKPTS": 2,
                "MAX_SMOKE_VRAM_GIB": 74.0,
                "MIN_FREE_DISK_GB": 120.0,
                "IS_COLAB": False,
                "PRIVATE_OUTPUT_REPO": True,
                "PRUNE_LOCAL_CKPTS_BETWEEN_STAGES": True,
                "RUN_SMOKE_BEFORE_FULL": False,
                "DEV_REPO": "org/dev",
                "DEV_REV": "v2",
                "V1_DEV_REPO": "org/v1dev",
                "V1_DEV_REV": "v1",
                "SEED": 42,
            }
            (drive_dir / "artifacts").mkdir()
            exec(compile(cell3_src, "<cell3_exec>", "exec"), ns)

            # Verify embedded files were written to WORK_DIR/v2_runtime
            for fname in mod.EMBEDDED_SOURCES:
                self.assertTrue((work_dir / "v2_runtime" / fname).is_file())

            # Test DiskGuard v3 atomic sentinel & two-tier pruning
            ckpts = work_dir / "ckpts"
            for step in ("002500", "005000", "007500", "010000"):
                (ckpts / step / "pretrained_model").mkdir(parents=True)
                (ckpts / step / "training_state").mkdir(parents=True)
                (ckpts / step / "pretrained_model" / "config.json").write_text("{}")
                (ckpts / step / "training_state" / "optimizer_state.safetensors").write_bytes(b"x" * 1024)
                if step != "010000":
                    (ckpts / step / "training_state" / "scheduler_state.json").write_text("{}")

            # Without newest scheduler_state.json -> ZERO deletions!
            acts0 = ns["run_disk_guard_v3"](ckpts, {"002500", "005000", "007500"}, work_dir=work_dir, max_local_ckpts=2)
            self.assertEqual(acts0, [])
            self.assertTrue((ckpts / "002500" / "training_state").is_dir())

            # Once newest scheduler_state.json lands:
            # - 002500 & 005000 are strictly older than newest 2 AND verified on Hub -> pruned completely
            # - 007500 is in newest 2 -> training_state pruned, pretrained_model KEPT
            # - 010000 is newest -> 100% untouched
            (ckpts / "010000" / "training_state" / "scheduler_state.json").write_text("{}")
            acts1 = ns["run_disk_guard_v3"](ckpts, {"002500", "005000", "007500"}, work_dir=work_dir, max_local_ckpts=2)
            self.assertTrue(len(acts1) >= 3)
            self.assertFalse((ckpts / "002500").exists())
            self.assertFalse((ckpts / "005000").exists())
            self.assertTrue((ckpts / "007500" / "pretrained_model").is_dir())
            self.assertFalse((ckpts / "007500" / "training_state").exists())
            self.assertTrue((ckpts / "010000" / "training_state" / "scheduler_state.json").is_file())

            # Test train_curve CSV extraction
            log_file = work_dir / "train.log"
            log_file.write_text(
                "step:100 loss:0.412 grdn:2.10 lr:1.0e-05 updt_s:0.45 data_s:0.02\n"
                "step:1.5k loss:0.088 grdn:0.92 lr:2.5e-05 updt_s:0.41 data_s:0.01\n",
                encoding="utf-8",
            )
            out_csv = work_dir / "curve.csv"
            n_rows = ns["parse_train_curve_csv"]([log_file], out_csv)
            self.assertEqual(n_rows, 2)
            csv_txt = out_csv.read_text(encoding="utf-8")
            self.assertIn("100,0.412,2.10,1.0e-05,0.45,0.02", csv_txt)
            self.assertIn("1500,0.088,0.92,2.5e-05,0.41,0.01", csv_txt)

            # Test 0-CU output repo namespace guard (blocks placeholders, strangers, and read-only org roles)
            validate_ns = ns["validate_output_repo_namespace"]
            stranger = {"name": "alice", "orgs": []}
            readonly_member = {"name": "bob", "orgs": [{"name": "yanshi-robotics", "roleInOrg": "read"}]}
            maintainer = {"name": "maintainer", "orgs": [{"name": "yanshi-robotics", "roleInOrg": "admin"}]}

            with self.assertRaises(ValueError):
                validate_ns("<your-hf-user>/so101-sort-en3-v2-smolvla", stranger, stage_label="smolvla")
            with self.assertRaises(ValueError):
                validate_ns("alice/so101-sort-YYYYMMDD", stranger, stage_label="smolvla")
            with self.assertRaises(ValueError):
                validate_ns("yanshi-robotics/so101-sort-en3-v2-smolvla", stranger, stage_label="smolvla")
            with self.assertRaises(ValueError):
                validate_ns("yanshi-robotics/so101-sort-en3-v2-smolvla", readonly_member, stage_label="smolvla")
            self.assertEqual(
                validate_ns("alice/so101-sort-en3-v2-smolvla", stranger, stage_label="smolvla"),
                "alice/so101-sort-en3-v2-smolvla",
            )
            self.assertEqual(
                validate_ns("yanshi-robotics/so101-sort-en3-v2-smolvla", maintainer, stage_label="smolvla"),
                "yanshi-robotics/so101-sort-en3-v2-smolvla",
            )

    def test_all_four_mirror_notebooks_exist_and_match_sha256(self):
        digests = set()
        for mp in mod.MIRROR_PATHS:
            self.assertTrue(mp.is_file(), f"Missing mirror notebook: {mp}")
            raw = mp.read_bytes()
            digests.add(hashlib.sha256(raw).hexdigest())
            nb = json.loads(raw.decode("utf-8"))
            self.assertEqual(len(nb["cells"]), 6)
        self.assertEqual(len(digests), 1, f"Mirror SHA-256 drift detected across {mod.MIRROR_PATHS}")
