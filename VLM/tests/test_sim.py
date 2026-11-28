"""Actual MuJoCo acceptance, not physical robot validation. No hardware access."""
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from VLM.config import load, Box
from VLM.geometry import Geometry
from VLM.evidence import Evidence
from VLM.sim.backend import World, SimArm, SimCapture
from VLM.geometry import Rejected
from Cartesian.target import Target
from VLM.sim.scene import boxes,load_scene

ROOT=Path(__file__).resolve().parents[2]
TEMP=ROOT/'temp/vlm-tests'

class SimTests(unittest.TestCase):
    def setUp(self):
        TEMP.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=TEMP)
        self.config=load(ROOT/'VLM/config.sim.json').model_copy(update={'evidence_root':Path(self.temp.name),'minimum_free_bytes':1})
        self.e=Evidence(self.config,'sim')
        self.g=Geometry(self.config)
        self.w=World(self.config,self.g,self.e)
    def tearDown(self):
        self.w.close();self.temp.cleanup()
    def test_fk_and_gripper_mapping(self):
        result=json.loads((self.e.root/'fk_validation.json').read_text())
        self.assertLess(result['max_position_m'],1e-4)
        self.assertLess(result['max_rotation_matrix_norm'],1e-3)
        self.assertEqual(self.w.model.neq,0) # No weld/attachment grasp.
        self.assertTrue(np.all(self.w.model.actuator_trntype==0))

    def test_contact_profile_retains_then_releases_without_attachment(self):
        # Known-pose engineering fixture, not a visual pick/place success.
        from VLM.sim.scene import build
        from VLM.geometry import q_from_deg
        cfg = load(ROOT/'VLM/config.sim.contact-v2.json')
        scene = load_scene(cfg.sim_scene)
        mj = self.w.mj
        model = mj.MjModel.from_xml_string(build(cfg, scene))
        data = mj.MjData(model)
        self.assertEqual(model.neq, 0)
        self.assertEqual(model.opt.noslip_iterations, 2)
        seed = q_from_deg(dict(shoulder_pan=24.06, shoulder_lift=18.9,
                              elbow_flex=2.72, wrist_flex=68.44, wrist_roll=114, gripper=48))
        grasp_xyz = (.24, -.100, .009)  # Fixture with the fixed jaw beside the packet.
        opened = self.g.solver.solve(seed, Target(grasp_xyz, math.pi/2, math.radians(114), 48))
        self.assertTrue(opened.converged)
        closed = opened.q_goal.copy(); closed[5] = 29
        lifted = self.g.solver.solve(closed.copy(), Target((.24, -.100, .049), math.pi/2, math.radians(114), 29))
        self.assertTrue(lifted.converged)
        joints = self.w.joints
        def values(q): return np.r_[q[:5], self.g.model.gripper_angle(q[5])]
        data.qpos[joints] = values(opened.q_goal)
        data.ctrl[:] = values(opened.q_goal)
        adr = model.joint('snack_free').qposadr[0]
        data.qpos[adr:adr+7] = [.24, -.075, .007, 1, 0, 0, 0]
        mj.mj_forward(model, data)
        # After initialization, object motion comes exclusively from mj_step.
        phases = [(opened.q_goal, closed, 1.5), (closed, closed, 2),
                  (closed, lifted.q_goal, 2), (lifted.q_goal, lifted.q_goal, 240)]
        for start, end, seconds in phases:
            steps = round(seconds/model.opt.timestep)
            for i in range(steps):
                data.ctrl[:] = values(start+(end-start)*(i+1)/steps)
                mj.mj_step(model, data)
        self.assertGreater(data.body('snack').xpos[2], .04)
        released = lifted.q_goal.copy(); released[5] = 70
        data.ctrl[:] = values(released)
        for _ in range(round(2/model.opt.timestep)):
            mj.mj_step(model, data)
        self.assertAlmostEqual(data.body('snack').xpos[2], scene['snack']['size'][2]/2, delta=.002)

    def test_viewer_edits_do_not_reach_physics(self):
        from contextlib import nullcontext
        from unittest.mock import MagicMock
        from VLM.sim.viewer import SnapshotViewer
        self.w.connect()
        handle = MagicMock()
        handle.lock.side_effect = nullcontext
        with patch('mujoco.viewer.launch_passive', return_value=handle):
            viewer = SnapshotViewer(self.w)
            try:
                original = self.w.model.opt.gravity.copy()
                viewer.model.opt.gravity[:] = 0
                viewer.data.qpos[:] = 0
                viewer.data.xfrc_applied[:] = 100
                self.assertTrue(viewer.update())
                np.testing.assert_array_equal(self.w.model.opt.gravity, original)
                self.assertIsNot(viewer.model, self.w.model)
                self.assertIsNot(viewer.data, self.w.data)
                self.assertTrue(np.all(viewer.data.xfrc_applied == 0))
                self.assertGreater(viewer.data.time, 0)
            finally:
                viewer.close()
    def test_gravity_contacts_and_realtime_idle(self):
        self.w.connect();start=self.w.snapshot()
        time.sleep(.6);end=self.w.snapshot()
        self.assertGreater(end['sim_time_s']-start['sim_time_s'],.4)
        z=end['qpos'][self.w.objadr+2]
        self.assertAlmostEqual(z,self.w.c['snack']['size'][2]/2,delta=.002)
        self.assertFalse(end['gripper_contact'])
    def test_reset_barrier_and_seed_record(self):
        self.w.connect();self.w.operation('begin',episode_id='test')
        with self.assertRaisesRegex(ValueError,'active_episode'):
            self.w.operation('reset',start_id='P1',seed=4)
        result=self.w.operation('end');self.assertFalse(result['success'])
        self.w.operation('reset',start_id='P1',seed=4)
        time.sleep(.05)
        self.assertEqual(self.w.snapshot()['reset_generation'],2)
        self.assertIn('"seed": 4',(self.e.root/'events.jsonl').read_text())
    def test_evaluator_requires_lift_and_full_containment(self):
        # Explicit isolated state fixture, never called by experiment control.
        self.w.reset_data('fixed',0);self.w.episode='fixture'
        self.w.stats={'lifted':False,'forbidden_contact':False,'hold_since':None,'hold_s':0.,'success':False}
        b=self.w.c['basket'];a=self.w.objadr
        self.w.data.qpos[a:a+3]=[*b['center'],b['bottom']+self.w.c['snack']['size'][2]/2]
        self.w.mj.mj_forward(self.w.model,self.w.data)
        self.w.assess(set(),[]);self.assertFalse(self.w.stats['success'])
        self.w.stats['lifted']=True
        self.w.assess(set(),[]);self.w.data.time+=4;self.w.assess(set(),[])
        self.assertTrue(self.w.stats['success'])
        self.w.assess(set(),[['robot','table']]);self.assertFalse(self.w.stats['success'])
    def test_geometry_alignment(self):
        self.assertEqual(self.config.obstacles,tuple(Box.model_validate(x) for x in boxes(load_scene(self.config.sim_scene))))
        # Closed basket is represented by walls, not a filled volume.
        self.assertEqual(len(self.config.obstacles),6)

    def test_reset_camera_generation_is_recoverable(self):
        self.w.connect()
        capture=SimCapture(self.w)
        def frames(generation, age=0):
            return {name:{'reset_generation':generation,
                          'host_received_monotonic_s':time.monotonic()-age,
                          'image':np.zeros((2,2,3),dtype=np.uint8)}
                    for name in ('top','wrist')}
        capture.frames=frames(self.w.snapshot()['reset_generation'])
        self.w.operation('reset',start_id='fixed',seed=0)
        # The reset acknowledgment publishes new state immediately. Old images
        # are a transient rejection, not a controller-ending camera failure.
        self.assertEqual(self.w.snapshot()['reset_generation'],2)
        with self.assertRaisesRegex(Rejected,'awaiting_reset_camera_frames'):
            capture.snapshot(3)
        capture.frames=frames(2)
        self.assertEqual(set(capture.snapshot(3)),{'top','wrist'})
        capture.frames=frames(2,age=4)
        with self.assertRaisesRegex(RuntimeError,'stale_sim_camera'):
            capture.snapshot(3)

    def test_engine_warning_aborts_instead_of_recovering(self):
        self.w.connect()
        self.w.warnings.append('injected numerical recovery warning')
        self.w.thread.join(timeout=2)
        self.assertFalse(self.w.thread.is_alive())
        self.assertIn('simulation_numerical_recovery',self.w.failure)

    def test_forearm_or_single_jaw_lift_does_not_count(self):
        self.w.reset_data('fixed',0);self.w.episode='isolated-negative-fixture'
        self.w.stats={'lifted':False,'forbidden_contact':False,'hold_since':None,'hold_s':0.,'success':False}
        self.w.data.qpos[self.w.objadr+2]=.10
        self.w.mj.mj_forward(self.w.model,self.w.data)
        self.w.assess({'lower_arm_so101_v1'},[])
        self.assertFalse(self.w.stats['lifted'])
        self.w.assess({'gripper'},[])
        self.assertFalse(self.w.stats['lifted'])
        self.w.assess({'gripper','moving_jaw_so101_v1'},[])
        self.assertTrue(self.w.stats['lifted'])

    def test_ik_leaves_room_for_measured_tracking_error(self):
        # Recorded non-contact approach seed from failed episode 2; an isolated
        # completion regression, not a scripted grasp or successful trajectory.
        seed=np.r_[np.radians([19.130542,-34.454065,25.691299,58.807003,54.123118]),70.]
        target=Target((.24,-.10,.11),math.radians(63),math.radians(66),70.)
        solution=self.g.solver.solve(seed,target)
        self.assertTrue(solution.converged)
        self.assertLess(solution.error.position_m,.0005)
        self.w.reset_data('fixed',0)
        values=np.r_[solution.q_goal[:5],self.g.model.gripper_angle(70)]
        self.w.data.qpos[self.w.joints]=values
        self.w.data.ctrl[self.w.actuators]=values
        for _ in range(500):self.w.mj.mj_step(self.w.model,self.w.data)
        self.w.publish(False)
        measured=SimArm(self.w).read_deg()
        from VLM.geometry import q_from_deg
        state=self.g.state(q_from_deg(measured))
        self.assertLess(np.linalg.norm(np.array(state['xyz_m'])-target.xyz),self.config.limits.position_tolerance_m)

    def test_basket_wall_blocks_a_free_packet(self):
        # Isolated physics fixture, not an autonomous placement trial.
        self.w.reset_data('fixed',0)
        b=self.w.c['basket'];a=self.w.objadr
        # Start nearer the right wall so floor friction cannot stop the packet
        # before the intended wall-contact exercise.
        self.w.data.qpos[a:a+3]=[b['center'][0]+b['inner_size'][0]/8,b['center'][1],.025]
        velocity=self.w.model.joint('snack_free').dofadr[0]
        self.w.data.qvel[velocity]=.5
        wall_contact=False
        for _ in range(500):
            self.w.mj.mj_step(self.w.model,self.w.data)
            names={self.w.mj.mj_id2name(self.w.model,self.w.mj.mjtObj.mjOBJ_GEOM,int(g))
                   for contact in self.w.data.contact for g in (contact.geom1,contact.geom2)}
            wall_contact |= 'basket_right' in names
            self.assertLess(self.w.data.xpos[self.w.snack][0],b['center'][0]+b['inner_size'][0]/2)
        self.assertTrue(wall_contact)
        self.assertGreater(self.w.data.xpos[self.w.snack][2],b['bottom'])


class SimRuntimeTests(unittest.TestCase):
    def test_reset_stop_and_camera_fault_with_real_renderer(self):
        from VLM.runtime import Runtime
        TEMP.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            folder=Path(folder)
            config=load(ROOT/'VLM/config.sim.json').model_copy(update={'evidence_root':folder/'evidence','minimum_free_bytes':1})
            path=folder/'config.json';path.write_text(config.model_dump_json())
            r=Runtime(config,path,'sim')
            with patch('VLM.runtime.LiveCapture',side_effect=AssertionError('physical camera access')):
                try:
                    r.start();old=r.call('observe');self.assertTrue(old['ok'])
                    self.assertNotIn('snack_xyz_m',r.call('state'))
                    self.assertTrue(r.call('begin',{'kind':'exploration','start_id':'fixed'})['ok'])
                    self.assertFalse(r.call('reset',{'start_id':'fixed','seed':0})['ok'])
                    self.assertTrue(r.call('end',{'source':'model','outcome':'failure','close':True})['ok'])
                    self.assertEqual(r.call('begin',{'kind':'exploration','start_id':'fixed'})['reason'],'fresh_reset_required_for_each_episode')
                    self.assertTrue(r.call('reset',{'start_id':'fixed','seed':0})['ok'])
                    deadline=time.monotonic()+3
                    while True:
                        fresh=r.call('observe')
                        if fresh['ok']:break
                        self.assertEqual(fresh['reason'],'awaiting_reset_camera_frames')
                        self.assertLess(time.monotonic(),deadline);time.sleep(.05)
                    self.assertTrue(r.thread.is_alive())
                    self.assertEqual(fresh['images']['top']['reset_generation'],2)
                    self.assertTrue(r.call('reset',{'start_id':'P1','seed':1})['ok'])
                    self.assertEqual(r.call('begin',{'kind':'evaluation','start_id':'P1'})['reason'],'three_confirmed_fixed_successes_required')
                    r.call('stop');before=r.call('state')['sim_time_s'];time.sleep(.15)
                    self.assertGreater(r.call('state')['sim_time_s'],before+.1)
                    r.capture.failure='injected_recording_failure'
                    r.thread.join(timeout=5)
                    self.assertFalse(r.thread.is_alive())
                    self.assertFalse(r.world.thread.is_alive())
                    self.assertFalse(r.capture.thread.is_alive())
                    self.assertIn('injected_recording_failure',r.fault)
                finally:r.close()

if __name__=='__main__':unittest.main()
