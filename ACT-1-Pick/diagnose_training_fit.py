"""Compare pretrained and adapted ACT on training episodes, never held-out validation.
No optimizer, robot, camera device, network service or model update is used.
"""
import argparse, csv, gc, json, time, platform, subprocess
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from finetune_camera import load_spec, make_config, check_package, assert_same_stats, evaluation_batch, masked_errors, digest, write_json

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--device',default='cuda');a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 torch.manual_seed(1000);torch.set_num_threads(4)
 spec=load_spec(a.config);cfg=make_config(spec,a.device)
 cfg.dataset.episodes=spec['split']['train'];cfg.dataset.image_transforms.enable=False
 ds=make_dataset(cfg);names=ds.meta.features['action']['names'];results=[];start=time.monotonic()
 checkpoints=[(0,Path(spec['base_policy']))]+[(n,Path(spec['output_dir'])/f'checkpoints/{n:06d}/pretrained_model') for n in (250,500,750,1000)]
 for step,cp in checkpoints:
  check_package(cp);assert_same_stats(spec['base_policy'],cp)
  cfg.policy.pretrained_path=cp
  policy=make_policy(cfg.policy,ds_meta=ds.meta).eval()
  pre,post=make_pre_post_processors(policy_cfg=cfg.policy,pretrained_path=cp,preprocessor_overrides={'device_processor':{'device':a.device}})
  totals={}
  with torch.inference_mode():
   for batch in DataLoader(ds,batch_size=8,shuffle=False,num_workers=0):
    obs,nt,target,pad=evaluation_batch(batch,ds.meta.camera_keys,pre)
    assert 'action' not in obs and 'action_is_pad' not in obs
    policy.reset();pred=policy.predict_action_chunk(obs);physical=post(pred).cpu()
    for ep in batch['episode_index'].unique().tolist():
     mask=batch['episode_index']==ep
     ns,n=masked_errors(pred[mask.to(pred.device)],nt[mask.to(nt.device)],pad[mask].to(pred.device))
     ps,pn=masked_errors(physical[mask],target[mask].cpu(),pad[mask].cpu());assert n==pn
     if int(ep) not in totals:totals[int(ep)]=[torch.zeros(6,dtype=torch.float64),torch.zeros(6,dtype=torch.float64),0,0]
     row=totals[int(ep)];row[0]+=ns.cpu().double();row[1]+=ps.double();row[2]+=n;row[3]+=int(mask.sum())
  def summarize(rows):
   n=sum(x[2] for x in rows);ns=sum(x[0] for x in rows)/n;ps=sum(x[1] for x in rows)/n
   return dict(valid_action_rows=n,observation_frames=sum(x[3] for x in rows),normalized_mae=ns.mean().item(),normalized_mae_per_joint=ns.tolist(),physical_mae_per_joint=ps.tolist())
  result=dict(step=step,model_sha256=digest(cp/'model.safetensors'),**summarize(list(totals.values())),episodes=[dict(episode_index=ep,**summarize([row])) for ep,row in sorted(totals.items())])
  results.append(result);print(json.dumps(result),flush=True)
  del policy,pre,post;gc.collect();torch.cuda.empty_cache()
 assert len({r['valid_action_rows'] for r in results})==1
 assert all(r['observation_frames']==len(ds) for r in results)
 write_json(a.output,dict(evaluation='training_fit_diagnostic_not_validation',robot_success_rate=None,episodes=cfg.dataset.episodes,joint_names=names,units=['degrees']*5+['0..100 gripper scale'],aggregation='all non-padded targets in each 100-action chunk; overlapping targets counted per prediction',augmentation=False,posterior_targets=False,config_sha256=digest(a.config),script_sha256=digest(Path(__file__)),dataset_sha256=spec['dataset_sha256'],torch_version=torch.__version__,python=platform.python_version(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),elapsed_s=time.monotonic()-start,results=results))
 with a.output.with_suffix('.csv').open('x') as f:
  w=csv.writer(f);w.writerow(['step','normalized_mae',*names]);w.writerows([[r['step'],r['normalized_mae'],*r['physical_mae_per_joint']] for r in results])
if __name__=='__main__':main()
