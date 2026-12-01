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
