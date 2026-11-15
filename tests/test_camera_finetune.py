"""CPU-only contract tests. No optimizer steps, GPU or robot access."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ACT-1-Pick'))
import finetune_camera as camera


class DataContractTests(unittest.TestCase):
    def test_split_rejects_leakage_and_missing_conditions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'split.csv'
            rows = ['episode_index,split,lighting,layout_id','0,train,A,a','1,train,B,b','2,dev,A,c','3,dev,B,d']
            path.write_text('\n'.join(rows))
            split, _ = camera.read_split(path, 4)
            self.assertEqual(split, {'train':[0,1], 'dev':[2,3]})
            path.write_text('\n'.join(rows+['0,dev,B,e']))
            with self.assertRaises(ValueError): camera.read_split(path, 4)
            path.write_text('\n'.join(rows[:-1]))
            with self.assertRaises(ValueError): camera.read_split(path, 4)

    def test_train_only_pilot_requires_explicit_mode_and_cannot_hide_dev(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'split.csv'
            path.write_text('episode_index,split,lighting,layout_id\n0,train,A,a\n1,train,A,b\n')
            with self.assertRaises(ValueError): camera.read_split(path, 2)
            split, _ = camera.read_split(path, 2, train_only_pilot=True)
            self.assertEqual(split, {'train':[0,1], 'dev':[]})
            with path.open('a') as f: f.write('2,dev,A,c\n')
            with self.assertRaises(ValueError): camera.read_split(path, 3, train_only_pilot=True)

    def test_stat_shape_exception_only_for_equal_scalar_bookkeeping(self):
        import torch
        self.assertTrue(camera.same_processor_stat('action.count', torch.tensor([90.]), torch.tensor(90.)))
        self.assertFalse(camera.same_processor_stat('action.count', torch.tensor([90.]), torch.tensor(5.)))
        self.assertFalse(camera.same_processor_stat('action.mean', torch.tensor([1.]), torch.tensor(1.)))
        self.assertFalse(camera.same_processor_stat('action.std', torch.ones(2), torch.ones(1,2)))

    def test_stats_override_is_removed_without_mutating_device_or_original(self):
        kw = dict(dataset_stats={'x':1}, preprocessor_overrides={
            'device_processor':{'device':'cpu'}, 'normalizer_processor':{'stats':{'x':2},'features':{'a':3}}},
            postprocessor_overrides={'unnormalizer_processor':{'stats':{'x':4}}})
        actual = camera.preserve_stats_kwargs(kw)
        self.assertNotIn('dataset_stats',actual)
        self.assertNotIn('stats',actual['preprocessor_overrides']['normalizer_processor'])
        self.assertEqual(actual['preprocessor_overrides']['device_processor'],{'device':'cpu'})
        self.assertEqual(kw['dataset_stats'],{'x':1})

    def test_padding_not_scored(self):
        import torch
        pred=torch.tensor([[[2.,4.],[999.,999.]]])
        truth=torch.zeros_like(pred)
        sums,n=camera.masked_errors(pred,truth,torch.tensor([[False,True]]))
        self.assertEqual(n,1)
        self.assertEqual(sums.tolist(),[2.,4.])
        with self.assertRaises(ValueError): camera.masked_errors(pred,truth,torch.ones((1,2),dtype=torch.bool))

    def test_evaluation_scales_images_and_hides_demonstrations(self):
        import torch
        batch = {"observation.images.top": torch.tensor([[[[0, 255]]]], dtype=torch.uint8),
                 "observation.state": torch.zeros(1, 2), "action": torch.ones(1, 2, 2),
                 "action_is_pad": torch.tensor([[False, True]])}
        def pre(sample):
            sample["action"] = sample["action"] * 2
            return sample
        obs, normalized, raw, mask = camera.evaluation_batch(batch, ["observation.images.top"], pre)
        self.assertNotIn("action", obs)
        self.assertNotIn("action_is_pad", obs)
        self.assertEqual(obs["observation.images.top"].flatten().tolist(), [0., 1.])
        self.assertTrue(torch.equal(raw, batch["action"]))
        self.assertTrue(torch.equal(normalized, raw * 2))
        self.assertEqual(mask.tolist(), [[False, True]])
        self.assertEqual(batch["observation.images.top"].dtype, torch.uint8)

    def test_trainer_processor_factory_restored_after_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        original = Mock(return_value=("pre", "post"))
        trainer = SimpleNamespace(make_pre_post_processors=original)
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with camera.source_processors(trainer, "/source"):
                trainer.make_pre_post_processors(pretrained_path="/source", dataset_stats={"new": 1},
                    preprocessor_overrides={"normalizer_processor": {"stats": {"new": 2}}})
                self.assertNotIn("dataset_stats", original.call_args.kwargs)
                self.assertNotIn("stats", original.call_args.kwargs["preprocessor_overrides"]["normalizer_processor"])
                raise RuntimeError("test failure")
        self.assertIs(trainer.make_pre_post_processors, original)

    def test_joint_order_is_checked(self):
        base={'type':'act','input_features':{'observation.state':{'shape':[2],'type':'STATE'}},'output_features':{}}
        info={'fps':30,'robot_type':'so101_follower','features':{'observation.state':{'shape':[2],'names':['a','b'],'dtype':'float32'}}}
        camera.validate_features(base,info,info)
        new=copy.deepcopy(info);new['features']['observation.state']['names'].reverse()
        with self.assertRaises(ValueError):camera.validate_features(base,info,new)

    def test_frozen_inputs_detect_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'base';base.mkdir();(base/'a').write_text('old')
            dataset=Path(folder)/'dataset';dataset.mkdir();(dataset/'a').write_text('data')
            cfg=Path(folder)/'config.json'
            camera.write_json(cfg,dict(schema_version=1,split={'train':[0],'dev':[1]},base_policy=str(base),dataset_root=str(dataset),base_sha256=camera.fingerprint(base),dataset_sha256=camera.fingerprint(dataset)))
            with patch.object(camera,'version',return_value='0.6.1'):camera.load_spec(cfg)
            (dataset/'a').write_text('changed')
            with self.assertRaises(ValueError):camera.load_spec(cfg)


class ActualPackageTests(unittest.TestCase):
    """Use --package via CAMERA_TEST_PACKAGE; absent fixtures are explicit skips."""
    def test_existing_package_load_roundtrip_and_parameter_groups(self):
        import os
        package=os.environ.get('CAMERA_TEST_PACKAGE')
        if not package:self.skipTest('Set CAMERA_TEST_PACKAGE to a local ACT pretrained_model')
        import torch
        from safetensors.torch import load_file
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        torch.set_num_threads(2)
        spec=dict(base_policy=package,dataset_repo_id='local/test',dataset_root='unused',
            output_dir='unused-output',split={'train':[0],'dev':[1]},lr=3e-6,backbone_lr=1e-6,
            brightness=[.9,1.1],contrast=[.9,1.1],steps=5000,save_freq=1000,batch_size=8,seed=1000)
        cfg=camera.make_config(spec,'cpu')
        self.assertFalse(cfg.resume)
        self.assertEqual(cfg.dataset.episodes,[0])
        policy=ACTPolicy.from_pretrained(package,config=cfg.policy).eval()
        original=load_file(str(Path(package)/'model.safetensors'))
        self.assertEqual(set(original),set(policy.state_dict()))
        for key,val in original.items():self.assertTrue(torch.equal(val,policy.state_dict()[key].cpu()),key)
        groups=policy.get_optim_params()
        self.assertEqual(groups[1]['lr'],1e-6)
        self.assertTrue(all(p.requires_grad for g in groups for p in g['params']))
        self.assertEqual(sum(p.numel() for g in groups for p in g['params']),sum(p.numel() for p in policy.parameters() if p.requires_grad))
        pre,post=make_pre_post_processors(policy_cfg=cfg.policy,pretrained_path=package,
            preprocessor_overrides={'device_processor':{'device':'cpu'}})
        action=torch.tensor([[[10.,20.,30.,40.,50.,60.]]])
        batch={'action':action.clone(),'observation.state':torch.zeros(1,6)}
        transformed=pre(batch)
        self.assertTrue(torch.allclose(post(transformed['action']).cpu(),action,atol=1e-5))
        obs={'observation.state':torch.zeros(1,6),**{k:torch.zeros(1,*f.shape) for k,f in cfg.policy.input_features.items() if 'images' in k}}
        with torch.inference_mode():expected=policy.predict_action_chunk(pre(copy.deepcopy(obs))).cpu()
        with tempfile.TemporaryDirectory() as folder:
            policy.save_pretrained(folder);pre.save_pretrained(folder);post.save_pretrained(folder)
            camera.assert_same_stats(package,folder)
            restored=ACTPolicy.from_pretrained(folder,config=cfg.policy).eval()
            pre2,post2=make_pre_post_processors(policy_cfg=cfg.policy,pretrained_path=folder,
                preprocessor_overrides={'device_processor':{'device':'cpu'}})
            with torch.inference_mode():actual=restored.predict_action_chunk(pre2(copy.deepcopy(obs))).cpu()
            self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
            self.assertTrue(torch.allclose(post2(transformed['action']).cpu(),action,atol=1e-5))


if __name__=='__main__':unittest.main()
