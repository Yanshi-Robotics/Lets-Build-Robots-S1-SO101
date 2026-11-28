"""Offline EP17 protocol tests. Images and actions are synthetic CPU fixtures."""
import copy
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'training')]
import handover_v2 as protocol
import prepare_data
from preparation_common import dataset_contract
from record_config import JOINT_FIELDS


def fixture(root):
    draft = {"protocol": "handover-v2", "protocol_sha256": protocol.protocol_hash(), "sources": [],
             "train_repo_id": "local/handover_v2_train", "dev_repo_id": "local/handover_v2_dev"}
    for snack in protocol.PROTOCOL['snacks']:
        for batch in protocol.PROTOCOL['batches']:
            name = snack['id'] + '-' + batch['id']
            src = dict(snack=snack['id'],split=batch['split'],batch=name,root=str(root/name),
                       repo_id='synthetic/'+name,recording_config=str(root/(name+'.json')),
                       episodes=list(range(10)),reviews=[])
            for slot in range(1,11):
                row = protocol.SCHEDULE[name,slot]
                handling=protocol.CONDITIONS[row['condition']]['endpoint'] in ('delivered','put_back')
                moving=row['condition'] in ('move_lateral','move_depth')
                src['reviews'].append(dict(slot=slot, planned_condition=row['condition'], episode_index=slot-1,
                     condition=row['condition'],qualified='yes',session_group=batch['split']+'-setup',
                     **{key:row[key] for key in ('layout','direction','target_region','hand_region','start_region',
                                                 'end_region','start_depth','end_depth')},
                     cue_frame=0,response_frame=1,settled_frame=1 if moving else None,
                     support_frame=1 if handling else None, release_frame=2 if handling else None,
                     clear_frame=2 if handling else None,end_frame=2,endpoint=protocol.CONDITIONS[row['condition']]['endpoint'],
                     returned_rest='yes', visibility='yes',intervention='no',reason='SYNTHETIC'))
            draft['sources'].append(src)
    return draft


class ProtocolTests(unittest.TestCase):
    def test_exact_instructions_are_independent_of_speech_aliases(self):
        instructions=json.loads((HERE/'tasks.json').read_text())
        self.assertEqual([{k:row[k] for k in ('id','instruction')} for row in instructions],
                         protocol.PROTOCOL['snacks'])
        for row in instructions:
            self.assertEqual(row['speech_aliases'],[row['instruction'].removeprefix('把').removesuffix('递给我。')])

    def test_slots_and_training_splits(self):
        protocol.validate_reviews(fixture(Path('/synthetic')))
        self.assertEqual(len(protocol.SCHEDULE),150)
        for name, spec in protocol.CONDITIONS.items():
            rows=[r for r in protocol.SCHEDULE.values() if r['condition']==name]
            self.assertEqual((len(rows),sum(r['split']=='dev' for r in rows)),
                             (15*spec['per_batch'],3*spec['per_batch']))
        self.assertEqual([r['condition'] for r in protocol.PROTOCOL['schedule'][:5]],protocol.PROTOCOL['first_five'])

    def test_each_batch_has_a_strict_initial_grid_even_for_moving_palms(self):
        protocol.validate_protocol(protocol.PROTOCOL)
        rows = protocol.PROTOCOL['schedule'][:10]
        self.assertEqual([(r['target_region'], r['start_region'], r['end_region']) for r in rows[1:3]],
                         [('left','middle','right'),('middle','middle','middle')])
        for mutation in ('duplicate_cell','old_hand_region','axis_mix','wrong_target','wrong_direction','no_hand_motion'):
            modified = copy.deepcopy(protocol.PROTOCOL)
            records = modified['schedule']
            if mutation == 'duplicate_cell':
                records[8].update(layout=records[0]['layout'],target_region='left',hand_region='left',
                                  start_region='left',end_region='left')
            if mutation == 'old_hand_region': records[1]['hand_region'] = records[1]['end_region']
            if mutation == 'axis_mix': records[6]['start_region'] = 'near'
            if mutation == 'wrong_target': records[0]['target_region'] = 'right'
            if mutation == 'wrong_direction': records[1]['direction'] = 'right_to_left'
            if mutation == 'no_hand_motion': records[5]['end_depth'] = 'far'
            with self.subTest(mutation), self.assertRaises(ValueError):
                protocol.validate_protocol(modified)

    def test_wrong_endpoints_missing_slot_and_leak(self):
        for key,value in [('endpoint','wrong'),('condition','no_hand'),('qualified','no'),('session_group','train-setup'),
                          ('end_frame',0),('layout','wrong'),('visibility','no')]:
            manifest=fixture(Path('/synthetic'))
            manifest['sources'][-1]['reviews'][-1][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                protocol.validate_reviews(manifest)

    def test_partial_pilot(self):
        data = fixture(Path('/synthetic'))
        for i, source in enumerate(data["sources"]):
            source["reviews"] = source["reviews"][:5] if i==0 else []
            source["episodes"] = source["episodes"][:5] if i==0 else []
        self.assertEqual(len(protocol.validate_reviews(data, complete=False)), 5)
        with self.assertRaisesRegex(ValueError,"cover each"):
            protocol.validate_reviews(data)

    def test_real_cpu_export_and_training_source(self):
        import datasets
        import numpy as np
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        datasets.disable_progress_bars()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=fixture(root)
            features={k:dict(dtype='float32',shape=(6,),names=JOINT_FIELDS) for k in ('action','observation.state')}
            for key in ('top','wrist'):
                features['observation.images.'+key]=dict(dtype='image',shape=(480,640,3),names=['height','width','channels'])
            image=np.zeros((480,640,3),dtype=np.uint8)
            cameras={k:dict(type='opencv',width=640,height=480,fps=30,fourcc='MJPG',rotation=i*180,index_or_path=i)
                     for i,k in enumerate(('top','wrist'))}
            for i,src in enumerate(manifest['sources']):
                text=prepare_data.TASKS[src['snack']]
                raw=Path(src['root'])
                config={'robot':dict(type='so101_follower',use_degrees=True,cameras=cameras,id='fake-f',port='fake-f',calibration_dir='fake'),
                        'teleop':dict(type='so101_leader',use_degrees=True,id='fake-l',port='fake-l',calibration_dir='fake'),
                        'dataset':dict(root=str(raw),repo_id=src['repo_id'],fps=30,single_task=text,push_to_hub=False)}
                Path(src['recording_config']).write_text(json.dumps(config))
                ds=LeRobotDataset.create(src['repo_id'],fps=30,features=features,root=raw,robot_type='so_follower',use_videos=False)
                count=11 if i==0 else 10
                for ep in range(count):
                    value=999 if ep==10 else (100 if src['split']=='dev' else 1)
                    for frame in range(3):
                        coords=np.full(6,value+frame*.01,dtype=np.float32)
                        ds.add_frame({'action':coords,'observation.state':coords.copy(),'task':text,
                                      'observation.images.top':image,'observation.images.wrist':image})
                    ds.save_episode()
                ds.finalize()
            first=manifest['sources'][0]
            rejected=dict(first['reviews'][0],qualified='no',episode_index=10,reason='SYNTHETIC excluded')
            first['reviews'].append(rejected)
            # Build through the same operator CSV and CLI-facing manifest as the kit.
            draft=copy.deepcopy(manifest)
            for src in draft['sources']:
                src['reviews']=[];src['episodes']=[]
            protocol.write_new_json(root/'manifest.draft.json',draft)
            review_rows=[dict(batch=s['batch'],**review) for s in manifest['sources'] for review in s['reviews']]
            protocol.write_csv(root/'review.csv',protocol.REVIEW_FIELDS,review_rows)
            reviewed=root/'reviewed.json'
            protocol.build_manifest(root,reviewed)
            actual=json.loads(reviewed.read_text())
            out=root/'export'
            result=prepare_data.export(actual,out,apply=True,require_recording_configs=True)
            adopted=prepare_data.export(actual,out,require_recording_configs=True,adopt_existing=True)
            self.assertEqual(adopted["episodeMap"],result["episodeMap"])
            self.assertEqual(result['counts'],{'train':120,'dev':30})
            self.assertEqual(len(result['episodeMap']),150)
            self.assertFalse(any(r['originalEpisode']==10 for r in result['episodeMap']))
            self.assertLess(json.loads((out/'train/meta/stats.json').read_text())['action']['mean'][0],2)
            contract=dataset_contract(out/'train',recording_config=first['recording_config'],
                                      require_provenance=True,repo_id=actual['train_repo_id'])
            self.assertEqual(contract['info']['total_episodes'],120)
            from VLA.evaluation.test_package_handover import exercise_synthetic_package
            from VLA.collection.test_native_recording import config as native_config, terminal
            from VLA.collection.recording_log import register
            import shutil
            native_root = root/"native-review"
            for src in manifest["sources"]:
                count = len(src["reviews"])
                raw = Path(src["root"])
                cfg = native_config(raw,"unused",prepare_data.TASKS[src["snack"]])
                cfg["dataset"].update(repo_id=src["repo_id"],num_episodes=count)
                log = root/(src["batch"]+".log")
                log.write_text(terminal(cfg,0,count))
                register(native_root,src["batch"],log,root)
            shutil.copy2(root/"review.csv",native_root/"review.csv")
            native = protocol.read_reviews(native_root)
            dest = root/"native-export"
            for split in ("train","dev"):
                shutil.copytree(out/split,dest/split)
            native_result = prepare_data.export(native,dest,require_recording_configs=True,adopt_existing=True)
            self.assertEqual(native_result["counts"],{"train":120,"dev":30})
            from preparation_common import handover_training_identity
            with self.assertRaisesRegex(ValueError,"120-episode train partition"):
                handover_training_identity(dest/"dev")
            source_file = Path(native["sources"][0]["recording_config"])
            self.assertEqual(dataset_contract(dest/"train",recording_config=source_file,require_provenance=True,
                                              repo_id=native["train_repo_id"])["info"]["total_episodes"],120)
            exercise_synthetic_package(self, dest/'train', json.loads(source_file.read_text()))
            (dest/"train"/"meta"/"unreviewed.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed after export verification"):
                dataset_contract(dest/"train",recording_config=source_file,require_provenance=True,
                                 repo_id=native["train_repo_id"])
            result['episodeMap'][0]['review']['condition']='no_hand'
            (out/'episode-map.json').write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,'branch evidence'):
                dataset_contract(out/'train',recording_config=first['recording_config'],
                                 require_provenance=True,repo_id=actual['train_repo_id'])


if __name__=='__main__':
    unittest.main()
