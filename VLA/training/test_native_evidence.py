"""Exercise native receipts on a small, explicitly synthetic filesystem fixture."""
import json
from enum import Enum
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from . import native_evidence as evidence


class NativeReceiptTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.train = root / "export/train"
        self.train.mkdir(parents=True)
        self.output = root / "test training"
        self.log = Path(str(self.output) + ".log")
        self.cfg = {"batch_size": 4, "steps": 100, "save_freq": 50, "seed": 42,
                    "dataset": {"repo_id": "local/test_train", "root": str(self.train)},
                    "policy": {"type": "smolvla", "pretrained_path": "models/base"},
                    "output_dir": str(self.output), "resume": False}
        (self.train.parent / "source-manifest.json").write_text(json.dumps({"train_repo_id": "local/test_train"}))
        self.config, self.receipt = root / "config.json", root / "start.json"
        self.config.write_text(json.dumps(self.cfg))
        self.ident = {"data_sha256": "synthetic-fixture"}
        self.addCleanup(patch.stopall)
        patch.object(evidence, "handover_training_identity", return_value=self.ident).start()
        evidence.begin(self.config, self.receipt)

    def save_step(self, n, cfg):
        checkpoint = self.output / "checkpoints" / str(n)
        state, pkg = checkpoint / "training_state", checkpoint / "pretrained_model"
        state.mkdir(parents=True)
        pkg.mkdir()
        (pkg / "train_config.json").write_text(json.dumps(cfg))
        (pkg / "model.safetensors").write_bytes(b"synthetic test weights")
        (state / "training_step.json").write_text(json.dumps({"step": n}))
        for f in ["optimizer_state.safetensors", "optimizer_param_groups.json", "rng_state.safetensors"]:
            (state / f).write_bytes(b"synthetic state")
        with self.log.open("a") as stream:
            stream.write("INFO native trainer " + pformat(cfg) + "\n")
            stream.write(f"INFO Checkpoint policy after step {n}\n")
        return pkg

    def test_effective_native_log_contains_nested_batches_and_enum_repr(self):
        class NormalizationMode(str, Enum):
            MEAN_STD = "MEAN_STD"
        cfg = self.cfg | {"eval": {"batch_size": 2}, "normalization_mapping": {"ACTION": NormalizationMode.MEAN_STD}}
        self.assertEqual(list(evidence.logged_configurations("INFO train.py:267 " + pformat(cfg))), [cfg])

    def test_resume_and_old_receipt(self):
        pkg = self.save_step(50, self.cfg)
        evidence.finish(pkg, self.receipt, self.log)
        resume = self.cfg | {"resume": True, "policy": self.cfg["policy"] | {"pretrained_path": str(pkg)}}
        final = self.save_step(100, resume)
        evidence.finish(final, self.receipt, self.log)
        for path, n in [(pkg, 50), (final, 100)]:
            self.assertEqual(evidence.verify_native_checkpoint(path, self.train)["checkpoint_step"], n)
        (pkg / "model.safetensors").write_bytes(b"different test fixture")
        with self.assertRaises(ValueError):
            evidence.verify_native_checkpoint(pkg, self.train)

    def test_edited_config_or_foreign_log(self):
        pkg = self.save_step(50, self.cfg)
        self.log.write_text(self.log.read_text().replace("local/test_train", "local/other"))
        with self.assertRaisesRegex(ValueError, "registered configuration"):
            evidence.finish(pkg, self.receipt, self.log)
        self.config.write_text("{}")
        with self.assertRaisesRegex(ValueError, "was changed"):
            evidence.finish(pkg, self.receipt, self.log)

    def test_do_not_register_preexisting_run(self):
        self.save_step(50, self.cfg)
        with self.assertRaisesRegex(ValueError, "fresh formal run"):
            evidence.begin(self.config, self.receipt.with_name("late.json"))


if __name__ == "__main__":
    main()
