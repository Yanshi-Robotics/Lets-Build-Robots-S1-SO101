"""Continuous physics owner, snapshot renderer and a measured-state arm adapter.

Only the physics thread touches live MjData. Commands are queued; renderers operate
on copies. The object free joint is written only by initialization/episode reset.
"""
from __future__ import annotations
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
import numpy as np
from . import dependencies
from .scene import build, load_scene
from ..capture import VideoRecorder
from ..evidence import atomic_json, stamp
from ..geometry import ALL_JOINTS, q_from_deg, deg_from_q, Rejected

class World:
    def __init__(self, config, geometry, evidence):
        self.c=load_scene(config.sim_scene)
        dependencies(self.c['renderer'])
        import mujoco
        self.mj=mujoco; self.cfg=config
        self.geometry=geometry; self.evidence=evidence
        xml=build(config,self.c)
        (evidence.root/'scene.xml').write_text(xml)
        self.model=mujoco.MjModel.from_xml_string(xml)
        self.data=mujoco.MjData(self.model)
        self.joints=[self.model.joint(n).qposadr[0] for n in ALL_JOINTS]
        self.actuators=[self.model.actuator(n).id for n in ALL_JOINTS]
        self.tcp=self.model.site('vlm_tcp').id
        self.snack=self.model.body('snack').id
        self.objadr=self.model.joint('snack_free').qposadr[0]
        self.lock=threading.Lock(); self.commands=queue.Queue(); self.quit=threading.Event()
        self.ready=threading.Event(); self.failure=None; self.snap=None; self.target=None
        self.episode=None; self.stats={}; self.reset_count=0
        self.thread=threading.Thread(target=self.run,name='vlm-sim-physics',daemon=False)
        self.verify_fk()
        self.warnings=[]
        mujoco.set_mju_user_warning(lambda message: self.warnings.append(message))

    def verify_fk(self):
        errors=[]
        rng=np.random.default_rng(101)  # Repeatable model correspondence probes, not task poses.
        for i in range(25):
            q=np.zeros(6) if i==0 else np.r_[rng.uniform(-.7,.7,5),rng.uniform(5,95)]
            values=np.r_[q[:5],self.geometry.model.gripper_angle(q[5])]
            self.data.qpos[self.joints]=values; self.mj.mj_forward(self.model,self.data)
            expected=self.geometry.model.fk(q)
            ep=float(np.linalg.norm(self.data.site_xpos[self.tcp]-expected[:3,3]))
            er=float(np.linalg.norm(self.data.site_xmat[self.tcp].reshape(3,3)-expected[:3,:3]))
            errors.append([ep,er])
        result={'samples':len(errors),'max_position_m':max(x[0] for x in errors),'max_rotation_matrix_norm':max(x[1] for x in errors)}
        atomic_json(self.evidence.root/'fk_validation.json',result)
        if result['max_position_m']>self.c['fk_position_tolerance_m'] or result['max_rotation_matrix_norm']>self.c['fk_orientation_tolerance_rad']:
            raise ValueError('simulation_TCP_or_joint_convention_mismatch:'+str(result))

    def reset_data(self,start,seed):
        if start not in self.c['starts']: raise ValueError('unknown_sim_start')
        self.mj.mj_resetData(self.model,self.data)
        q=q_from_deg(self.cfg.offline_state_deg)
        values=np.r_[q[:5],self.geometry.model.gripper_angle(q[5])]
        self.data.qpos[self.joints]=values; self.target=values.copy(); self.data.ctrl[self.actuators]=values
        x,y,yaw=self.c['starts'][start]
        a=self.objadr
        self.data.qpos[a:a+7]=[x,y,self.c['snack']['size'][2]/2+.001,math.cos(yaw/2),0,0,math.sin(yaw/2)]
        self.mj.mj_forward(self.model,self.data)
        self.reset_count+=1
        self.evidence.event('sim_reset',start_id=start,seed=seed,reset_generation=self.reset_count,
                            seed_effect='deterministic preset; no hidden random perturbation')
        self.stats={}; self.episode=None
        self.publish(False)

    def publish(self,contact):
        state={'qpos':self.data.qpos.copy(),'qvel':self.data.qvel.copy(),'ctrl':self.data.ctrl.copy(),'sim_time_s':float(self.data.time),'host_monotonic_s':time.monotonic(),'reset_generation':self.reset_count,'gripper_contact':contact}
        with self.lock: self.snap=state
        return state

    def connect(self):
        self.thread.start()
        if not self.ready.wait(self.c['startup_timeout_s']): raise RuntimeError('sim_start_timeout')
        if self.failure: raise RuntimeError(self.failure)

    def operation(self,kind,**values):
        reply=queue.Queue(maxsize=1); self.commands.put((kind,values,reply))
        try: result=reply.get(timeout=self.c['startup_timeout_s'])
        except queue.Empty: raise RuntimeError('sim_owner_timeout') from None
        if isinstance(result,Exception): raise result
        return result

    def snapshot(self):
        with self.lock:
            if self.failure: raise RuntimeError(self.failure)
            if self.snap is None: raise RuntimeError('no_sim_state')
            return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self.snap.items()}

    def contacts(self):
        touching=set(); forbidden=[]; deepest=0.
        for contact in self.data.contact:
            g1,g2=int(contact.geom1),int(contact.geom2)
            b1,b2=int(self.model.geom_bodyid[g1]),int(self.model.geom_bodyid[g2])
            names=[self.mj.mj_id2name(self.model,self.mj.mjtObj.mjOBJ_GEOM,g) or '' for g in (g1,g2)]
            deepest=max(deepest,-float(contact.dist)) if self.snack in (b1,b2) or (b1==0)!=(b2==0) else deepest
            if self.snack in (b1,b2):
                other=b2 if b1==self.snack else b1
                if other: touching.add(self.mj.mj_id2name(self.model,self.mj.mjtObj.mjOBJ_BODY,other))
            elif (b1==0) != (b2==0):
                # A physical robot/table or robot/basket contact invalidates this task attempt.
                forbidden.append(names)
                deepest=max(deepest,-float(contact.dist))
        fingers={'gripper','moving_jaw_so101_v1'}
        return touching, forbidden, deepest, bool(touching & fingers)

    def assess(self,touching,forbidden):
        if self.episode is None: return
        pos=self.data.xpos[self.snack]; rot=self.data.xmat[self.snack].reshape(3,3)
        half=np.array(self.c['snack']['size'])/2
        corners=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])]) @ rot.T+pos
        b=self.c['basket']; low=np.array(b['center'])-np.array(b['inner_size'])/2; high=np.array(b['center'])+np.array(b['inner_size'])/2
        inside=bool(np.all(corners[:,:2]>low) and np.all(corners[:,:2]<high) and np.min(corners[:,2])>=b['bottom']-self.c['containment_tolerance_m'] and np.max(corners[:,2])<b['height'])
        st=self.stats; st['lifted'] |= bool(np.min(corners[:,2])>self.c['lift_height_m'] and {'gripper','moving_jaw_so101_v1'}.issubset(touching))
        st['forbidden_contact'] |= bool(forbidden)
        clear=np.linalg.norm(self.data.site_xpos[self.tcp]-pos)>np.linalg.norm(half)+self.c['clearance_m']
        valid=st['lifted'] and inside and not touching and clear and not st['forbidden_contact']
        st['hold_since']=st['hold_since'] if valid and st['hold_since'] is not None else (float(self.data.time) if valid else None)
        st['hold_s']=0. if st['hold_since'] is None else float(self.data.time)-st['hold_since']
        st['success']=st['hold_s']>=self.cfg.success_hold_seconds
        st.update(inside_basket=inside,released=not bool(touching),gripper_clear=bool(clear))

    def run(self):
        stream=None
        try:
            self.reset_data(self.c['initial_start'],self.c['initial_seed'])
            origin=time.monotonic(); next_publish=0.; next_flush=origin
            stream=(self.evidence.root/'simulation_truth.jsonl').open('w')
            while not self.quit.is_set():
                while not self.commands.empty():
                    kind,args,reply=self.commands.get_nowait()
                    try:
                        if kind=='target': self.target=np.array(args['values']); result={}
                        elif kind=='reset':
                            if self.episode is not None: raise ValueError('cannot_reset_active_episode')
                            self.reset_data(args['start_id'],args['seed']); origin=time.monotonic(); next_publish=0.; result={}
                        elif kind=='begin':
                            self.episode=args['episode_id']; self.stats={'lifted':False,'forbidden_contact':False,'hold_since':None,'hold_s':0.,'success':False}; result={}
                        elif kind=='end':
                            result={**self.stats,'episode_id':self.episode,'mode':'sim','sim_time_s':float(self.data.time)}
                            self.evidence.event('sim_evaluation',**result); self.episode=None
                        else: raise ValueError('unknown_sim_operation')
                        reply.put(result)
                    except Exception as exc: reply.put(exc)
                desired=time.monotonic()-origin
                lag=desired-self.data.time
                if lag>self.c['maximum_lag_s']: raise RuntimeError('simulation_time_lag_exceeded')
                if lag<self.c['timestep_s']:
                    self.quit.wait(min(self.c['timestep_s'],max(0.,self.data.time-desired))); continue
                self.data.ctrl[self.actuators]=self.target
                before_time=float(self.data.time)
                self.mj.mj_step(self.model,self.data)
                if self.warnings or abs(self.data.time-before_time-self.c['timestep_s'])>1e-8:
                    raise RuntimeError('simulation_numerical_recovery:'+str(self.warnings))
                if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all(): raise RuntimeError('nonfinite_simulation')
                touching,forbidden,depth,contact=self.contacts()
                self.assess(touching,forbidden)
                if depth>self.c['penetration_limit_m']: raise RuntimeError('task_contact_penetration_limit')
                if self.data.time>=next_publish:
                    next_publish=self.data.time+1/self.c['physics_publish_hz']
                    state=self.publish(contact)
                    self.ready.set()
                    stream.write(json.dumps({'episode_id':self.episode,'sim_time_s':state['sim_time_s'],'host_monotonic_s':state['host_monotonic_s'],'snack_xyz_m':self.data.xpos[self.snack].tolist(),'snack_quat_wxyz':self.data.xquat[self.snack].tolist(),'robot_qpos':self.data.qpos[self.joints].tolist(),'reset_generation':self.reset_count,'contact_bodies':sorted(touching),'forbidden_contacts':forbidden,'evaluation':self.stats})+'\n')
                    if time.monotonic()>=next_flush:
                        self.evidence.check_disk();stream.flush();os.fsync(stream.fileno());next_flush=time.monotonic()+1
        except Exception as exc:
            with self.lock: self.failure=f'{type(exc).__name__}:{exc}'
            self.ready.set()
        finally:
            if stream: stream.close()
            while not self.commands.empty():
                _,_,reply=self.commands.get_nowait();reply.put(RuntimeError('simulation_exited'))

    def close(self):
        self.quit.set()
        if self.thread.ident is not None: self.thread.join()
        self.mj.set_mju_user_warning(None)

class SimArm:
    def __init__(self,world): self.world=world; self.torque_on=True
    def connect(self): self.world.connect()
    def read_deg(self):
        s=self.world.snapshot(); values=s['qpos'][self.world.joints]
        lo,hi=self.world.geometry.model.limits['gripper']
        q=np.r_[values[:5],(values[5]-lo)/(hi-lo)*100]
        # Small soft joint-limit excursions are a simulator fault, not silently clipped.
        return deg_from_q(q)
    def send_deg(self,values):
        q=q_from_deg(values)
        self.world.operation('target',values=[*q[:5],self.world.geometry.model.gripper_angle(q[5])])
    def close(self,release_torque=False): self.world.close()
    def contact_settled(self):
        s=self.world.snapshot(); adr=self.world.model.joint('gripper').dofadr[0]
        return s['gripper_contact'] and abs(s['qvel'][adr])<self.world.c['contact_speed_rad_s']

class SimCapture:
    def __init__(self,world):
        self.world=world;self.frames={};self.lock=threading.Lock();self.failure=None
        self.quit=threading.Event();self.ready=threading.Event();self.results={}
        self.thread=threading.Thread(target=self.run,name='vlm-sim-render',daemon=False)
    def start(self):
        self.thread.start()
        if not self.ready.wait(self.world.c['startup_timeout_s']): raise RuntimeError('sim_render_start_timeout')
        if self.failure: raise RuntimeError(self.failure)
    def run(self):
        # Force Mesa software rendering; never silently use the host NVIDIA GPU.
        # Environment was configured before MuJoCo import by dependencies().
        renderer=None; recorders={}
        try:
            w=self.world;mj=w.mj;c=w.c
            data=mj.MjData(w.model)
            # Import after software EGL environment is set; mujoco imported GLContext earlier,
            # so startup entrypoint sets the same environment before importing mujoco.
            renderer=mj.Renderer(w.model,height=c['image_size'][1],width=c['image_size'][0])
            from OpenGL import GL
            backend=GL.glGetString(GL.GL_RENDERER).decode()
            if not any(s in backend.lower() for s in ('llvmpipe','softpipe','software')): raise RuntimeError('software_renderer_required:'+backend)
            w.evidence.event('sim_renderer',backend=backend,mujoco_version=mj.__version__)
            recorders={n:VideoRecorder(w.evidence,n,c['render_fps'],c['record_segment_s']) for n in ('top','wrist','side')}
            while not self.quit.is_set():
                began=time.monotonic();s=w.snapshot()
                data.qpos[:]=s['qpos'];data.qvel[:]=s['qvel'];data.ctrl[:]=s['ctrl'];data.time=s['sim_time_s'];mj.mj_forward(w.model,data)
                frames={}
                for name,rec in recorders.items():
                    renderer.update_scene(data,camera=name)
                    frame=renderer.render()[:,:,::-1].copy()
                    meta={'source':'simulated_camera','sim_time_s':s['sim_time_s'],'reset_generation':s['reset_generation'],'host_received_monotonic_s':began,'host_received_at':stamp(),'hardware_exposure_at':None,'synchronized':True}
                    rec.write(frame,meta)
                    if name!='side': frames[name]={'image':frame,**meta}
                if time.monotonic()-began>c['maximum_frame_interval_s']:
                    raise RuntimeError('simulation_render_deadline_exceeded')
                with self.lock:self.frames=frames
                self.ready.set()
                self.quit.wait(max(0,1/c['render_fps']-(time.monotonic()-began)))
        except Exception as exc:
            with self.lock:self.failure=f'{type(exc).__name__}:{exc}'
            self.ready.set()
        finally:
            for name,rec in recorders.items():
                try:rec.close_segment()
                except Exception as exc:self.failure=self.failure or str(exc)
                self.results[name]=rec.results
            if renderer:renderer.close()
    def error(self):return self.failure or self.world.failure
    def snapshot(self,max_age_s):
        if self.error():raise RuntimeError(self.error())
        with self.lock:
            if len(self.frames)!=2:raise RuntimeError('missing_sim_camera')
            now=time.monotonic();generation=self.world.snapshot()['reset_generation']
            if any(f['reset_generation']!=generation for f in self.frames.values()):
                raise Rejected('awaiting_reset_camera_frames')
            if any(now-f['host_received_monotonic_s']>max_age_s for f in self.frames.values()):raise RuntimeError('stale_sim_camera')
            return {n:{**f,'image':f['image'].copy(),'capture_age_s':now-f['host_received_monotonic_s']} for n,f in self.frames.items()}
    def stop(self):
        self.quit.set()
        if self.thread.ident is not None:self.thread.join()
        return {'mode':'sim','closed':True,'videos':self.results,'error':self.error(), 'time_base':'sim_time_s in per-frame metadata; AVI nominal FPS may differ from actual wall throughput'}
    def locate(self,pixel):
        # Known simulator camera calibration only; no object pose/depth is consulted.
        w=self.world;m=w.model;data=w.mj.MjData(m);w.mj.mj_forward(m,data)
        cam=m.camera('top').id; width,height=w.c['image_size'];u,v=pixel
        if not np.isfinite([u,v]).all() or not 0<=u<width or not 0<=v<height:raise ValueError('pixel_outside_image')
        f=height/(2*math.tan(math.radians(m.cam_fovy[cam])/2))
        ray=data.cam_xmat[cam].reshape(3,3)@np.array([(u-width/2)/f,-(v-height/2)/f,-1.])
        origin=data.cam_xpos[cam];scale=-origin[2]/ray[2]
        if scale<=0:raise ValueError('ray_misses_table')
        xyz=origin+scale*ray
        table=w.c['table'];low=np.array(table['center'])[:2]-np.array(table['size'])[:2]/2;high=low+np.array(table['size'])[:2]
        if np.any(xyz[:2]<low) or np.any(xyz[:2]>high):raise ValueError('outside_table')
        return {'xyz_m':xyz.tolist(),'plane':'table','source':'known_simulator_camera_calibration','depth_estimated':False,'limitation':'table plane only; raised objects produce parallax; not a real calibration'}
