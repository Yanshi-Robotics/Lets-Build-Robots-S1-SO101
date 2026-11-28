"""Recording-boundary tests. Metadata/configuration only; no device/model instances."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('record_config',Path(__file__).with_name('record_config.py'))
record=importlib.util.module_from_spec(spec)
spec.loader.exec_module(record)

class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='ep17-record-preflight-')
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.path=self.base/'original-recording.json'
        self.root=self.base/'raw'
        self.config={
            'robot':{'type':'so101_follower','use_degrees':True,'cameras':{
                name:{'type':'opencv','index_or_path':i,'width':640,'height':480,'fps':30,'fourcc':'MJPG','rotation':rotation}
                for i,(name,rotation) in enumerate([('top',0),('wrist',180)])}},
            'teleop':{'type':'so101_leader','use_degrees':True},
            'dataset':{'root':str(self.root),'repo_id':'local/mahua-train-01','single_task':record.TASKS['mahua'],'fps':30,'push_to_hub':False},
        }
    def save(self):
        self.path.write_text(json.dumps(self.config))
    def metadata(self):
        info={'robot_type':'so_follower','fps':30,'features':{
            name:{'dtype':'float32','shape':[6],'names':record.JOINT_FIELDS.copy()}
            for name in ['observation.state','action']}}
        for name in ['top','wrist']:
            info['features']['observation.images.'+name]={'dtype':'video','shape':[480,640,3]}
        p=self.root/'meta/info.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(info))
        from lerobot.datasets.io_utils import write_tasks
        import pandas as pd
        write_tasks(pd.DataFrame({"task_index":[0]},index=[self.config["dataset"]["single_task"]]),self.root)
        return p,info
    def test_new_config_and_explicit_normalized_legacy_config(self):
        for value in [True,False]:
            self.config['robot']['use_degrees']=value
            self.config['teleop']['use_degrees']=value
            self.save()
            result=record.check_recording_config(self.path)
            self.assertIs(result['use_degrees'],value)
            self.assertIs(result['hardware_opened'],False)
    def test_missing_units_are_not_silently_defaulted(self):
        for section in ['robot','teleop']:
            trial=copy.deepcopy(self.config);del trial[section]['use_degrees'];self.path.write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError,'explicit boolean'):
                record.check_recording_config(self.path)
    def test_conflicting_units_and_duplicate_camera_rejected(self):
        self.config['teleop']['use_degrees']=False;self.save()
        with self.assertRaisesRegex(ValueError,'unit settings differ'):record.check_recording_config(self.path)
        self.config['teleop']['use_degrees']=True
        self.config['robot']['cameras']['wrist']['index_or_path']=0;self.save()
        with self.assertRaisesRegex(ValueError,'same device'):record.check_recording_config(self.path)
    def test_resume_needs_original_config_and_named_field_metadata(self):
        self.save();self.metadata()
        self.assertEqual(record.check_recording_config(self.path,True)['mode'],'resume')
        with self.assertRaisesRegex(ValueError,'directory exists'):record.check_recording_config(self.path)
        args=argparse.Namespace(cameras=self.base/'cameras.json',episodes=5,repo_id='local/mahua-train-01',root=self.root,resume=True)
        args.cameras.write_text(json.dumps(self.config['robot']['cameras']))
        with self.assertRaisesRegex(ValueError,'--resume-config'):record.build(args)
    def test_actual_installed_robot_alias_and_wrong_robot(self):
        from lerobot.robots.so_follower import SO101Follower
        self.assertEqual(SO101Follower.name,'so_follower')
        self.save();path,info=self.metadata()
        self.assertEqual(record.check_recording_config(self.path,True)['mode'],'resume')
        info['robot_type']='other_robot';path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError,'robot type'):record.check_recording_config(self.path,True)
    def test_saved_task_and_resume_generator_task_are_locked(self):
        self.save();self.metadata()
        from lerobot.datasets.io_utils import write_tasks
        import pandas as pd
        write_tasks(pd.DataFrame({'task_index':[0]},index=[record.TASKS['macadamia-crisp']]),self.root)
        with self.assertRaisesRegex(ValueError,'task text differs'):record.check_recording_config(self.path,True)
        self.metadata()
        args=argparse.Namespace(cameras=self.base/'cameras.json',episodes=5,repo_id='local/mahua-train-01',root=self.root,resume=True,resume_config=self.path,use_degrees=True,snack='macadamia-crisp')
        args.cameras.write_text(json.dumps(self.config['robot']['cameras']))
        with self.assertRaisesRegex(ValueError,'Resume task differs'):record.build(args)
    def test_explicit_diagnostic_is_separate_from_handover(self):
        self.config['dataset'].update(single_task=record.DIAGNOSTIC_TASK,num_episodes=1);self.save()
        with self.assertRaisesRegex(ValueError,'--diagnostic'):record.check_recording_config(self.path)
        self.assertEqual(record.check_recording_config(self.path,diagnostic=True)['task_kind'],'diagnostic')
        self.config['dataset']['single_task']=record.TASKS['mahua'];self.save()
        with self.assertRaisesRegex(ValueError,'independent Rest'):record.check_recording_config(self.path,diagnostic=True)
    def test_resume_rejects_changed_joint_order_camera_shape_and_fps(self):
        self.save()
        for mutation,expected in [
            (lambda info:info['features']['action']['names'].reverse(),'same six named joints'),
            (lambda info:info['features']['observation.images.wrist'].update(shape=[640,480,3]),'camera dimensions'),
            (lambda info:info.update(fps=15),'FPS differs'),
        ]:
            path,info=self.metadata();mutation(info);path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError,expected):record.check_recording_config(self.path,True)

if __name__=='__main__':unittest.main()
