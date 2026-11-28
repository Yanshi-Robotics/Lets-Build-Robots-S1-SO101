import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from .continue_train import checkpoint_inventory, prepare_run, processor_arguments, preserve_processor_statistics, main
from .prepare_data import validate_manifest, export
from .control_contract import ControlSession
from .observe_training import eligible_windows, observe
from .evaluate_development import aggregate, rank_candidates, noise_seed, validate_plan, json_safe

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.c0 = self.root / "C0"
        self.c0.mkdir()
        for name, data in {"config.json": {"type": "smolvla"}, "policy_preprocessor.json": {"steps": [{"registry_name": "normalizer_processor", "state_file": "norm.safetensors"}]}, "policy_postprocessor.json": {"steps": [{"registry_name": "unnormalizer_processor", "state_file": "norm.safetensors"}]}}.items():
            (self.c0 / name).write_text(json.dumps(data))
        for name in ("model.safetensors", "norm.safetensors"):
            (self.c0 / name).write_bytes(b"test-fixture-not-model-weights")
        self.cfg = {"dataset": {"repo_id": "course/train"}, "output_dir": str(self.root / "C1")}
    def test_incomplete_checkpoint_is_rejected(self):
        checkpoint_inventory(self.c0)
        (self.c0 / "norm.safetensors").unlink()
        with self.assertRaises(ValueError): checkpoint_inventory(self.c0)
    def test_processor_state_cannot_escape(self):
        (self.c0 / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"state_file": "../secret"}]}))
        with self.assertRaises(ValueError): checkpoint_inventory(self.c0)
    def test_new_run_rejects_resume_existing_output_and_episode_filter(self):
        for change in ({"resume": True}, {"output_dir": str(self.c0)}, {"dataset": {"repo_id": "x", "episodes": [0]}}):
            with self.assertRaises(ValueError): prepare_run({**self.cfg, **change}, self.c0)
        cfg = prepare_run(self.cfg, self.c0)
        self.assertFalse(cfg["resume"])
        self.assertFalse(cfg["policy"]["push_to_hub"])
        self.assertFalse(cfg["wandb"]["enable"])
        self.assertEqual(self.cfg["output_dir"], str(self.root / "C1"))
    def test_stats_override_preserves_other_overrides(self):
        kwargs = {"dataset_stats": {"new": 3}, "preprocessor_overrides": {"normalizer_processor": {"stats": {"new": 3}, "features": {"state": 6}, "norm_map": "old"}, "device_processor": {"device": "cpu"}}, "postprocessor_overrides": {"unnormalizer_processor": {"stats": {"new": 3}, "features": {"action": 6}}}}
        original = copy.deepcopy(kwargs)
        frozen = processor_arguments(kwargs, "checkpoint")
        self.assertNotIn("dataset_stats", frozen)
        self.assertNotIn("stats", frozen["preprocessor_overrides"]["normalizer_processor"])
        self.assertEqual(frozen["preprocessor_overrides"]["device_processor"], {"device": "cpu"})
        self.assertEqual(kwargs, original)
        self.assertEqual(processor_arguments(kwargs, "dataset"), kwargs)
    def test_factory_restored_on_failure(self):
        def factory(*args, **kwargs): return kwargs
        trainer = SimpleNamespace(make_pre_post_processors=factory)
        with self.assertRaises(RuntimeError):
            with preserve_processor_statistics(trainer, self.c0, "checkpoint"):
                result = trainer.make_pre_post_processors(pretrained_path=self.c0, dataset_stats={"new": 2})
                self.assertNotIn("dataset_stats", result)
                raise RuntimeError("controlled failure")
        self.assertIs(trainer.make_pre_post_processors, factory)
    def test_wrong_factory_checkpoint_rejected(self):
        trainer = SimpleNamespace(make_pre_post_processors=lambda **kw: kw)
        with preserve_processor_statistics(trainer, self.c0, "checkpoint"):
            with self.assertRaises(ValueError): trainer.make_pre_post_processors(pretrained_path=self.root / "other")
    def test_inspection_creates_no_output(self):
        path = self.root / "recipe.json"
        path.write_text(json.dumps(self.cfg))
        mapping = self.root / "map.json"
        mapping.write_text(json.dumps({"episodeMap": validate_manifest(self.manifest())}))
        result = main(["--checkpoint", str(self.c0), "--config", str(path), "--episode-map", str(mapping), "--inspect-only"])
        self.assertEqual(result["initialStep"], 0)
        self.assertEqual(result["optimizer"], "new")
        self.assertFalse((self.root / "C1").exists())
    def manifest(self):
        return {"training_repo_id": "course/train", "sources": {
            name: {"root": str(self.root / name), "repo_id": f"course/{name}",
                   "train": [{"episode": i, "batch": f"{name}-train"} for i in range(train)],
                   "dev": [{"episode": i, "batch": f"{name}-dev"} for i in range(train, train + dev)]}
            for name, train, dev in (("old", 120, 30), ("new", 36, 12))}}
    def test_split_mapping_and_offsets(self):
        mapping = validate_manifest(self.manifest())
        self.assertEqual(len(mapping), 198)
        self.assertEqual(sorted(x["mergedTrainEpisode"] for x in mapping if x["split"] == "train"), list(range(156)))
        self.assertTrue(all(x["mergedTrainEpisode"] is None for x in mapping if x["split"] == "dev"))
        self.assertEqual(export(self.manifest(), self.root / "derived")["training"], 156)
        self.assertFalse((self.root / "derived").exists())
    def test_overlap_and_batch_leakage_rejected(self):
        for field, value in (("episode", 0), ("batch", "old-train")):
            manifest = self.manifest()
            manifest["sources"]["old"]["dev"][0][field] = value
            with self.assertRaises(ValueError): validate_manifest(manifest)
    def test_handoff_discards_pending_and_late_results(self):
        control = ControlSession()
        generation = control.switch_owner("policy")
        self.assertTrue(control.receive("policy", generation, [1, 2, 3]))
        self.assertEqual(control.send_next(), 1)
        control.switch_owner("expert")
        self.assertEqual(control.pending, [])
        self.assertFalse(control.receive("policy", generation, [9]))
        self.assertIsNone(control.send_next())
        newer = control.switch_owner("policy")
        self.assertFalse(control.receive("policy", generation, [8]))
        self.assertTrue(control.receive("policy", newer, [4]))
        self.assertEqual(control.send_next(measured_state=3), 4)
        self.assertEqual(control.log[-1]["measured"], 3)
    def test_episode_weighting_does_not_equal_window_weighting(self):
        rows = []
        for group, count in (("old",30),("new",12)):
            for ep in range(count):
                for frame in range(10 if ep == 0 else 1):
                    rows.append({"group":group,"episode":ep,"frame":frame,"repeat":0,"loss":2.0 if ep==0 else 1.0})
        scores = aggregate(rows)
        self.assertAlmostEqual(scores["old"],31/30)
        self.assertAlmostEqual(scores["new"],13/12)
        with self.assertRaises(ValueError): aggregate(rows + [rows[0]])
    def test_minimax_selection_is_declared_and_balances_groups(self):
        rows = rank_candidates({"old":2,"new":4},[
            {"name":"new-only","old":4,"new":1,"step":1000},
            {"name":"balanced","old":2.2,"new":3,"step":2000}])
        self.assertEqual(rows[0]["name"],"balanced")
        self.assertGreater(rows[0]["old"],2) # selection does not hide a regression
        self.assertEqual(noise_seed("old",1,2,0),noise_seed("old",1,2,0))
        self.assertNotEqual(noise_seed("old",1,2,0),noise_seed("new",1,2,0))
    def test_window_counts_include_tail_rule(self):
        self.assertEqual(eligible_windows([0,10],[10,30],4),[6,16])
        with self.assertRaises(ValueError): eligible_windows([0],[],0)
    def test_observer_preserves_updates_and_restores_references(self):
        def update_policy(train_metrics,policy,batch,optimizer): return "unchanged-result"
        trainer=SimpleNamespace(update_policy=update_policy,make_train_eval_datasets=lambda cfg:None,make_optimizer_and_scheduler=lambda cfg,policy:None)
        mapping=validate_manifest(self.manifest())
        output=self.root/"observations";output.mkdir()
        with observe(trainer,output,mapping) as record:
            self.assertEqual(trainer.update_policy(None,None,{"episode_index":[0,120,155]},None),"unchanged-result")
            self.assertEqual(record["sampledWindows"],{"old":1,"new":2})
            self.assertEqual(record["batches"],1)
        self.assertIs(trainer.update_policy,update_policy)
    def test_missing_normalizer_declaration_rejected(self):
        (self.c0 / "policy_preprocessor.json").write_text(json.dumps({"steps": []}))
        with self.assertRaises(ValueError): checkpoint_inventory(self.c0)
    def test_plan_rejects_invalid_stride_and_mixed_development(self):
        plan={"candidates":[{"name":"C1","step":1000}],"datasets":{"old":{"root":"old-dev","repo_id":"course/old-dev"},"new":{"root":"new-dev","repo_id":"course/new-dev"}}}
        self.assertEqual(validate_plan(plan),10)
        for stride in (0,-1,True,1.5):
            with self.assertRaises(ValueError): validate_plan({**plan,"stride":stride})
        bad=copy.deepcopy(plan);bad["datasets"]["new"]["root"]="old-dev"
        with self.assertRaises(ValueError): validate_plan(bad)
    def test_unbounded_ratio_is_honest_valid_json(self):
        result=rank_candidates({"old":0,"new":1},[{"name":"C1","step":1000,"old":1,"new":1}])
        encoded=json.dumps(json_safe(result),allow_nan=False)
        self.assertIn("unbounded",encoded)
    def test_batch_leakage_across_sources_rejected(self):
        manifest=self.manifest();manifest["sources"]["new"]["dev"][0]["batch"]="old-train"
        with self.assertRaises(ValueError): validate_manifest(manifest)
if __name__ == "__main__": unittest.main()
