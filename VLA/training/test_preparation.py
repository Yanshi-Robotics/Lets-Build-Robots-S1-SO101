"""File/metadata preparation checks only. Synthetic metadata; no model is created."""
import importlib.util,json,hashlib,tempfile,argparse
from pathlib import Path
from unittest.mock import patch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.io_utils import write_info
from lerobot.scripts.lerobot_replay import ReplayConfig
import draccus
course=Path(__file__).resolve().parents[2]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
prep=load('prep',course/'VLA/training/prepare_smolvla.py');download=load('dl',course/'VLA/training/download_base.py');record=load('record',course/'VLA/collection/record_config.py')
with tempfile.TemporaryDirectory(prefix='vla-preparation-') as tmp:
 root=Path(tmp)/'training-metadata'
 features={k:{'dtype':'float32','shape':(6,),'names':['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos']} for k in ['observation.state','action']}
 features.update({f'observation.images.{k}':{'dtype':'video','shape':(480,640,3),'names':['height','width','channels']} for k in ['top','wrist']})
 meta=LeRobotDatasetMetadata.create('local/synthetic_metadata_only',fps=30,features=features,root=root,robot_type='so101_follower',use_videos=True)
 meta.info.total_episodes=120;meta.info.total_tasks=1;write_info(meta.info,root)
 from lerobot.datasets.io_utils import write_tasks
 import pandas as pd
 write_tasks(pd.DataFrame({'task_index':[0]}, index=['把小麻花递给我。']),root)
 (root/'meta/stats.json').write_text(json.dumps({k:{'mean':[0.]*6,'std':[1.]*6} for k in ['observation.state','action']}))
 smol_base=course/'models/smolvla-base'
 smol_vlm=course/'models/smolvlm2-500m'
 if not (smol_base/'config.json').is_file():
  from lerobot.configs import PreTrainedConfig
  from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
  smol_base=Path(tmp)/'synthetic-smolvla-base';smol_base.mkdir()
  (smol_base/'config.json').write_text(json.dumps(draccus.encode(SmolVLAConfig(device='cpu'),PreTrainedConfig)))
  (smol_base/'model.safetensors').write_bytes(b'synthetic')
 if not (smol_vlm/'config.json').is_file():
  smol_vlm=Path(tmp)/'synthetic-smolvlm2-500m';smol_vlm.mkdir()
  (smol_vlm/'config.json').write_text('{}');(smol_vlm/'tokenizer_config.json').write_text('{}')
 for steps,batch in [(50,4),(50,2),(50,1),(20000,4)]:
  cfg=prep.prepare(smol_base,'local/synthetic_metadata_only',root,Path(tmp)/str(steps),steps,batch,smol_vlm)
  assert cfg['steps']==steps and cfg['batch_size']==batch and cfg['seed']==42
  assert cfg['wandb']['enable'] is False and cfg['policy']['push_to_hub'] is False
  assert set(cfg['policy']['input_features'])=={'observation.state','observation.images.top','observation.images.wrist'}
  assert cfg['policy']['output_features']['action']['shape']==(6,) or cfg['policy']['output_features']['action']['shape']==[6]
  assert cfg['policy']['freeze_vision_encoder'] and cfg['policy']['train_expert_only'] and cfg['policy']['train_state_proj']
  assert cfg['save_freq']==(50 if steps==50 else 1000)
  assert cfg["policy"]["type"]=="smolvla"
  from lerobot.configs.train import TrainPipelineConfig
  decoded=draccus.decode(TrainPipelineConfig,cfg)
  assert decoded.policy.type=="smolvla"
  assert decoded.dataset.image_transforms.enable is True
  assert decoded.dataset.image_transforms.tfs["affine"].weight==0.0
  for tf_name in ("brightness","contrast","saturation","hue","sharpness"):
   assert decoded.dataset.image_transforms.tfs[tf_name].weight==1.0
  json.dumps(cfg,default=str)
 meta.info.total_episodes=121;write_info(meta.info,root)
 try:prep.prepare(smol_base,'local/synthetic_metadata_only',root,Path(tmp)/'bad',20000,4)
 except ValueError as exc:assert '120' in str(exc)
 else:raise AssertionError('Wrong formal membership accepted')
 for invalid_steps,invalid_batch in [(0,4),(50,0)]:
  try:prep.prepare(smol_base,'local/synthetic_metadata_only',root,Path(tmp)/'bad',invalid_steps,invalid_batch)
  except ValueError as exc:assert 'positive' in str(exc)
  else:raise AssertionError('Non-positive training parameters accepted')
 try:prep.prepare(smol_base,'local/synthetic_metadata_only',Path(tmp)/'missing-local',Path(tmp)/'bad',50,4)
 except ValueError as exc:assert 'local training metadata' in str(exc)
 else:raise AssertionError('Missing local dataset accepted')
 cameras=Path(tmp)/'cameras.json';cameras.write_text(json.dumps({k:{'type':'opencv','index_or_path':i,'width':640,'height':480,'fps':30} for i,k in enumerate(['top','wrist'])}))
 a=argparse.Namespace(cameras=cameras,follower_port='test-follower',leader_port='test-leader',follower_id='f',leader_id='l',follower_calibration=Path('calibration/follower'),leader_calibration=Path('calibration/leader'),repo_id='local/rest-diagnostic',root=Path(tmp)/'rest',episodes=1,snack=None,diagnostic=True,episode_seconds=60,resume=False,use_degrees=True)
 config=record.build(a)
 assert config['robot']['use_degrees'] and config['teleop']['use_degrees']
 assert config['dataset']['single_task']==record.DIAGNOSTIC_TASK
 replay=draccus.decode(ReplayConfig,{'robot':config['robot'],'dataset':{'repo_id':'local/rest-diagnostic','root':'datasets/rest-diagnostic','episode':0,'fps':30},'play_sounds':False})
 assert replay.dataset.episode==0 and replay.dataset.fps==30
 f=Path(tmp)/'partial';f.write_bytes(b'correct bytes')
 item={'size':f.stat().st_size,'hashKind':'sha256','expectedHash':hashlib.sha256(f.read_bytes()).hexdigest()}
 assert download.verify(f,item)
 f.write_bytes(b'corrupt bytes');assert not download.verify(f,item)
 item={'size':f.stat().st_size,'hashKind':'git-sha1','expectedHash':hashlib.sha1(b'blob '+str(f.stat().st_size).encode()+b'\0'+f.read_bytes()).hexdigest()}
 assert download.verify(f,item)
print('PASS: real LeRobot metadata/config parsing, two cameras, six dimensions, 50/20000 steps, 4/2/1 batches, upload/tracking disabled, train scope, 120-member guard, both degree flags, separate replay schema and corrupt-file rejection. Synthetic metadata only; no model, training, camera or robot run.')
