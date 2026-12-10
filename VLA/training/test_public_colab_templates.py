"""Pure-CPU audit suite verifying all 4 public Colab notebooks in `notebooks/` are general, safe templates."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from unittest import TestCase

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

EXPECTED_PUBLIC_NOTEBOOKS = (
    "vla_sorting_v2_serial_colab.ipynb",
    "smolvla_so101_train_template.ipynb",
    "pi05_so101_colab_template.ipynb",
    "groot_n17_so101_colab_template.ipynb",
)

FORBIDDEN_SUBSTRINGS = (
    "/home/",
    "yanshi_vla_colab",
    "yanshi_colab_backups",
    "$SEASON_MODELS",
    "so101-dual-sort-en3-demo",
    "so101-smolvla-sort-en3-v2-96ep-20261130",
    "so101-pi05-sort-en3-v2-96ep-20261130",
    "so101-groot-sort-en3-v2-96ep-20261130",
)

OUTPUT_ASSIGN_RE = re.compile(
    r'^(?:OUTPUT_REPO_ID|OUTPUT_HF_NAMESPACE|SMOLVLA_OUT_REPO|PI05_OUT_REPO|GROOT_OUT_REPO)\s*=\s*"([^"]*)"',
    re.MULTILINE,
)


class TestPublicColabTemplates(TestCase):
    def test_exact_public_notebook_inventory(self):
        actual = sorted(p.name for p in NOTEBOOKS_DIR.glob("*.ipynb"))
        self.assertEqual(actual, sorted(EXPECTED_PUBLIC_NOTEBOOKS))

    def test_all_four_notebooks_are_general_safe_and_valid_ast(self):
        for name in EXPECTED_PUBLIC_NOTEBOOKS:
            with self.subTest(notebook=name):
                path = NOTEBOOKS_DIR / name
                nb = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(nb.get("nbformat"), 4)
                cells = nb.get("cells", [])
                self.assertGreaterEqual(len(cells), 6)

                code_sources: list[str] = []
                for idx, cell in enumerate(cells):
                    src = "".join(cell.get("source", []))
                    if cell.get("cell_type") == "code":
                        ast.parse(src, filename=f"{name}:cell_{idx}.py")
                        code_sources.append(src)

                full_text = "\n".join("".join(c.get("source", [])) for c in cells)

                # Zero personal paths, secrets, internal env vars, or org backup dirs
                for bad in FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(bad, full_text, f"{name} still contains forbidden string {bad!r}")
                self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{20,}\b", full_text))
                self.assertIsNone(re.search(r"\b(?:ghp_|github_pat_|sk-)[A-Za-z0-9_-]{20,}\b", full_text))

                # HF default visibility policy: public by default (avoid 100 GB free org/user private cap)
                self.assertIn("PRIVATE_OUTPUT_REPO = False", full_text)
                self.assertNotIn("PRIVATE_OUTPUT_REPO = True", full_text)

                # Zero hardcoded yanshi-robotics output model repos in Cell 1 config
                cell1_src = "".join(cells[1].get("source", []))
                out_matches = OUTPUT_ASSIGN_RE.findall(cell1_src)
                self.assertTrue(out_matches, f"{name} missing output repo config in Cell 1")
                for val in out_matches:
                    self.assertNotIn(
                        "yanshi-robotics",
                        val,
                        f"{name} Cell 1 hardcodes yanshi-robotics in output default: {val!r}",
                    )
                self.assertIn("<your-hf-user>", cell1_src)

                # 0-CU write-namespace guard present in Cell 3/4
                self.assertIn("roleInOrg", full_text)
                self.assertIn("whoami", full_text)

                # Local pullback commands always exclude training checkpoints
                self.assertIn('--exclude "checkpoints/*"', full_text)

                # All 4 notebooks enforce V2 Watchdog v2, DiskGuard v3, schema v3 streaming eval, and zero lerobot-record
                self.assertIn("upload_idle_sec: float = 1800.0", full_text)
                self.assertIn("scheduler_state.json", full_text)
                self.assertIn("--stream-hub-tags", full_text)
                self.assertIn("--dataset.return_uint8=true", full_text)
                self.assertNotIn("lerobot-record", full_text)

    def test_standalone_templates_embed_canonical_v2_scripts_and_clean_headers(self):
        import base64
        import gzip
        import hashlib

        expected_embeds = {
            "smolvla_so101_train_template.ipynb": {
                "run_smolvla_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_smolvla_v2_train.py",
                "eval_dev_and_probe.py": REPO_ROOT / "VLA" / "evaluation" / "eval_dev_and_probe.py",
            },
            "pi05_so101_colab_template.ipynb": {
                "run_pi05_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_pi05_v2_train.py",
                "eval_dev_and_probe.py": REPO_ROOT / "VLA" / "evaluation" / "eval_dev_and_probe.py",
            },
            "groot_n17_so101_colab_template.ipynb": {
                "eval_dev_and_probe.py": REPO_ROOT / "VLA" / "evaluation" / "eval_dev_and_probe.py",
            },
        }
        for name, sources in expected_embeds.items():
            with self.subTest(notebook=name):
                nb = json.loads((NOTEBOOKS_DIR / name).read_text(encoding="utf-8"))
                header = "".join(nb["cells"][0]["source"])
                self.assertIn("EP20", header)
                self.assertNotIn("EP19", header)
                self.assertNotIn("EP21", header)
                self.assertNotIn("72 条", header)

                cell3_src = "".join(nb["cells"][3]["source"])
                ns: dict = {}
                for node in ast.parse(cell3_src).body:
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in {"EMBEDDED_SCRIPTS_B64", "EMBEDDED_SCRIPTS_SHA256"}:
                                exec(compile(ast.Module(body=[node], type_ignores=[]), "<cell3>", "exec"), {}, ns)
                self.assertEqual(set(ns["EMBEDDED_SCRIPTS_B64"].keys()), set(sources.keys()))
                for script_name, canonical_path in sources.items():
                    raw = gzip.decompress(base64.b64decode(ns["EMBEDDED_SCRIPTS_B64"][script_name].encode("ascii")))
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), ns["EMBEDDED_SCRIPTS_SHA256"][script_name])
                    self.assertEqual(raw, canonical_path.read_bytes())

                full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
                self.assertIn("lerobot-rollout", full_text)
                self.assertIn("--strategy.type=base", full_text)
                self.assertNotIn("--strategy.type=episodic", full_text)
                self.assertIn("TARGET_SAMPLE_STEPS", full_text)
                self.assertIn("already_trained", full_text)
                self.assertIn("copy_best_to", full_text)
                if name == "smolvla_so101_train_template.ipynb":
                    self.assertIn("SMOLVLA_V2_SCRIPT", full_text)
                    self.assertIn("--policy.use_amp=false", full_text)
                    self.assertIn("--duration=45", full_text)
                    self.assertIn("--rename_map=", full_text)
                elif name == "pi05_so101_colab_template.ipynb":
                    self.assertIn("PI05_V2_SCRIPT", full_text)
                    self.assertIn("--pi05-freeze-vocab", full_text)
                    self.assertIn("--pi05-mask-action-pad", full_text)
                elif name == "groot_n17_so101_colab_template.ipynb":
                    self.assertIn("--policy.tune_vlln=true", full_text)
                    self.assertIn("--policy.use_flash_attention=false", full_text)
                    self.assertIn("--check-bf16-parity", full_text)
