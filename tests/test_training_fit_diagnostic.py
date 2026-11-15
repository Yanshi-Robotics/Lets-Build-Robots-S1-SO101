"""CPU checks for the EP16 training-fit diagnostic; no hardware or model run."""
import importlib.util,sys,unittest,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ACT-1-Pick'))
from finetune_camera import masked_errors,evaluation_batch,evaluate
class FitTests(unittest.TestCase):
 def test_padding_does_not_score_fake_targets(self):
  pred=torch.tensor([[[2.,4.],[1000.,1000.]],[[4.,8.],[6.,12.]]]);target=torch.zeros_like(pred)
  total,count=masked_errors(pred,target,torch.tensor([[False,True],[False,False]]))
  self.assertEqual(count,3);self.assertEqual(total.tolist(),[12.,24.])
 def test_invalid_outputs_rejected(self):
  with self.assertRaises(ValueError):masked_errors(torch.tensor([[[float('nan')]]]),torch.zeros(1,1,1),torch.zeros(1,1,dtype=torch.bool))
 def test_targets_removed_and_images_scaled(self):
  batch={'observation.images.top':torch.full((1,3,2,2),255,dtype=torch.uint8),'observation.state':torch.zeros(1,6),'action':torch.ones(1,2,6),'action_is_pad':torch.zeros(1,2,dtype=torch.bool)}
  obs,nt,target,pad=evaluation_batch(batch,['observation.images.top'],lambda x:x)
  self.assertNotIn('action',obs);self.assertNotIn('action_is_pad',obs);self.assertEqual(obs['observation.images.top'].max(),1);self.assertTrue(torch.equal(target,batch['action']))
 def test_no_validation_fallback(self):
  with patch('finetune_camera.load_spec', return_value={'split': {'train': [0], 'dev': []}}):
   with self.assertRaisesRegex(ValueError,'no independent development'):
    evaluate(SimpleNamespace(config=Path('unused-pilot.json'), device='cpu'))
 def test_saved_results_aggregate_by_valid_count(self):
  data=json.loads((ROOT/'tests/fixtures/ep16-training-fit.json').read_text())
  self.assertIsNone(data['robot_success_rate']);self.assertEqual([r['step'] for r in data['results']],[0,250,500,750,1000])
  for r in data['results']:
   self.assertEqual(r['observation_frames'],1648);self.assertEqual(r['valid_action_rows'],140050)
   self.assertEqual(len(r['episodes']),5)
   for key in ['normalized_mae_per_joint','physical_mae_per_joint']:
    for j in range(6):
     value=sum(e[key][j]*e['valid_action_rows'] for e in r['episodes'])/r['valid_action_rows']
     self.assertAlmostEqual(value,r[key][j],places=10)
if __name__=='__main__':unittest.main()
