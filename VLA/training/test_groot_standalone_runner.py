"""Unit tests for standalone GR00T N1.7 runner (gate probe, disk guard, CLI invariants)."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from VLA.training.run_groot_sort_en3_standalone import (
    GATED_GROOT_REPOS,
    build_groot_train_cmd,
    main,
    prune_pushed_older_optimizer_states,
    verify_gated_groot_repos,
)


class TestGrootStandaloneRunner(unittest.TestCase):
    def test_gated_repos_include_cosmos_reason2(self) -> None:
        self.assertIn("nvidia/GR00T-N1.7-3B", GATED_GROOT_REPOS)
        self.assertIn("nvidia/Cosmos-Reason2-2B", GATED_GROOT_REPOS)

    def test_verify_gated_groot_repos_raises_actionable_url_on_403(self) -> None:
        def fake_download(repo_id: str, filename: str, repo_type: str = "model") -> str:
            if repo_id == "nvidia/Cosmos-Reason2-2B":
                raise PermissionError("403 Client Error: GatedRepoError")
            return "/tmp/config.json"

        with self.assertRaisesRegex(RuntimeError, r"https://huggingface\.co/nvidia/Cosmos-Reason2-2B"):
            verify_gated_groot_repos(download_fn=fake_download)

    def test_verify_gated_groot_repos_passes_when_all_accessible(self) -> None:
        seen: list[str] = []

        def fake_download(repo_id: str, filename: str, repo_type: str = "model") -> str:
            seen.append(f"{repo_id}:{filename}")
            return "/tmp/config.json"

        out = verify_gated_groot_repos(download_fn=fake_download)
        self.assertEqual(out, list(GATED_GROOT_REPOS))
        self.assertIn("nvidia/Cosmos-Reason2-2B:config.json", seen)

    def test_prune_pushed_older_optimizer_states_preserves_pretrained_and_latest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpts = Path(td) / "checkpoints"
            for step in ("002000", "004000", "006000"):
                pm = ckpts / step / "pretrained_model"
                ts = ckpts / step / "training_state"
                pm.mkdir(parents=True)
                ts.mkdir(parents=True)
                (pm / "config.json").write_text('{"type": "groot"}', encoding="utf-8")
                (pm / "model.safetensors").write_bytes(b"w" * 64)
                (ts / "optimizer_state.safetensors").write_bytes(b"o" * 128)

            pruned = prune_pushed_older_optimizer_states(ckpts, remote_tags={"002000", "006000"})
            self.assertEqual(pruned, [("002000", 128)])
            self.assertFalse((ckpts / "002000" / "training_state").exists())
            self.assertTrue((ckpts / "002000" / "pretrained_model" / "model.safetensors").is_file())
            self.assertTrue((ckpts / "004000" / "training_state" / "optimizer_state.safetensors").is_file())
            self.assertTrue((ckpts / "006000" / "training_state" / "optimizer_state.safetensors").is_file())

    def test_build_groot_train_cmd_syncs_max_steps_and_disables_flash_attn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd = build_groot_train_cmd(
                dataset_repo_id="yanshi-robotics/so101-dual-sort-en3-72ep-20261127",
                dataset_revision="v1.0-sort-en3-72ep",
                output_dir=Path(td) / "out",
                job_name="test_groot",
                steps=12000,
                batch_size=32,
                save_freq=2000,
                output_repo_id="yanshi-robotics/so101-groot-dual-sort-en3-72ep-12k-20261127",
                num_workers=8,
            )
            joined = " ".join(cmd)
            self.assertIn("--steps=12000", cmd)
            self.assertIn("--policy.max_steps=12000", cmd)
            self.assertIn("--policy.use_flash_attention=false", cmd)
            self.assertIn("--policy.use_relative_actions=false", cmd)
            self.assertIn("--policy.action_decode_transform=none", cmd)
            self.assertIn("--policy.report_to=none", cmd)
            self.assertIn("--save_checkpoint_to_hub=true", cmd)
            self.assertIn("--num_workers=8", cmd)
            self.assertNotIn("affine", joined)

    def test_cli_dry_run_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["--dry-run", f"--work-dir={td}"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("nvidia/Cosmos-Reason2-2B", out)
            self.assertIn("--policy.max_steps=12000", out)


if __name__ == "__main__":
    unittest.main()
