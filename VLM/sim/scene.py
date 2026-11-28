"""Build task geometry around pinned upstream robot, preserving its dynamics."""
from pathlib import Path
import json
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent

def vec(values):
    return ' '.join(str(float(v)) for v in values)

def camera(parent, name, c):
    pos, at = np.array(c['pos']), np.array(c['lookat'])
    z = pos - at; z /= np.linalg.norm(z)
    up = np.array([0., 1., 0.]) if name == 'top' else np.array([0., 0., 1.])
    if name == 'wrist': up = np.array([0., 1., 0.])
    x = np.cross(up,z); x /= np.linalg.norm(x); y = np.cross(z,x)
    E.SubElement(parent,'camera',name=name,pos=vec(pos),xyaxes=vec([*x,*y]),fovy=str(c['fovy']))

def boxes(c):
    t,b=c['table'],c['basket']; x,y=b['center']; sx,sy=b['inner_size']; w=b['wall']; h=b['height']; bottom=b['bottom']
    return [dict(name='table',center_m=t['center'],size_m=t['size'],base_mount_contact=True),
      dict(name='basket_bottom',center_m=[x,y,bottom/2],size_m=[sx+2*w,sy+2*w,bottom]),
      dict(name='basket_left',center_m=[x-sx/2-w/2,y,h/2],size_m=[w,sy+2*w,h]),
      dict(name='basket_right',center_m=[x+sx/2+w/2,y,h/2],size_m=[w,sy+2*w,h]),
      dict(name='basket_front',center_m=[x,y-sy/2-w/2,h/2],size_m=[sx,w,h]),
      dict(name='basket_back',center_m=[x,y+sy/2+w/2,h/2],size_m=[sx,w,h])]

def build(config, c):
    root=E.parse(HERE/'vendor/so101.xml').getroot()
    root.find('compiler').set('meshdir',str(HERE/'vendor/assets'))
    root.find('option').set('timestep',str(c['timestep_s']))
    # Explicit experiment profile; leave the pinned upstream model untouched.
    for name, value in c.get('contact_solver', {}).items():
        root.find('option').set(name, str(value))
    visual=root.find('visual')
    E.SubElement(visual,'global',offwidth=str(c['image_size'][0]),offheight=str(c['image_size'][1]))
    E.SubElement(visual,'headlight',ambient='0.35 0.35 0.35',diffuse='0.5 0.5 0.5')
    for m in root.findall('./asset/material'):
        if 'sts3215' not in m.attrib['name']: m.set('rgba','0.55 0.57 0.59 1')
    E.SubElement(root.find('default'),'geom',solref=vec(c['contact_solref']))
    world=root.find('worldbody'); grip=root.find(".//body[@name='gripper']")
    urdf=E.parse(config.model_dir/'so101_new_calib.urdf')
    origin=urdf.find(".//joint[@name='gripper_frame_joint']/origin")
    q=Rotation.from_euler('xyz',[float(v) for v in origin.attrib['rpy'].split()]).as_quat()
    E.SubElement(grip,'site',name='vlm_tcp',pos=origin.attrib['xyz'],quat=vec([q[3],*q[:3]]),size='0.001',rgba='0 0 0 0')
    for name in ('top','side'): camera(world,name,c['cameras'][name])
    camera(grip,'wrist',c['cameras']['wrist'])
    E.SubElement(world,'light',pos=vec(c['light']['pos']),dir='0 0 -1',diffuse=vec(c['light']['diffuse']),castshadow='false')
    for box in boxes(c):
        E.SubElement(world,'geom',name=box['name'],type='box',pos=vec(box['center_m']),size=vec(np.array(box['size_m'])/2),rgba='0.045 0.05 0.06 1' if box['name']=='table' else '0.65 0.65 0.61 1',friction=vec(c['table' if box['name']=='table' else 'basket']['friction']))
    # A perforated basket appearance over conservative, solid collision walls.
    b=c['basket'];bx,by=b['center'];sx,sy=b['inner_size'];h=b['height'];wall=b['wall']
    for g in world.findall('geom'):
        if g.get('name','').startswith('basket_') and g.get('name')!='basket_bottom':g.set('rgba','0 0 0 0')
    def bar(pos,size):
        E.SubElement(world,'geom',type='box',pos=vec(pos),size=vec(size),rgba='.65 .65 .61 1',contype='0',conaffinity='0',group='2')
    for y in (by-sy/2-wall/2,by+sy/2+wall/2):
        for x in np.linspace(bx-sx/2,bx+sx/2,15):bar([x,y,h/2],[wall*.3,wall/2,h/2])
        for z in np.linspace(.01,h,6):bar([bx,y,z],[sx/2+wall,wall/2,wall*.3])
    for x in (bx-sx/2-wall/2,bx+sx/2+wall/2):
        for y in np.linspace(by-sy/2,by+sy/2,11):bar([x,y,h/2],[wall/2,wall*.3,h/2])
        for z in np.linspace(.01,h,6):bar([x,by,z],[wall/2,sy/2,wall*.3])
    # Non-contact installation-board perforation marks; do not change the table collision plane.
    for x in np.linspace(-.07,.07,8):
        for y in np.linspace(-.13,.13,12):
            E.SubElement(world,'geom',type='cylinder',pos=vec([x,y,.0002]),size='.0025 .0002',rgba='.01 .01 .015 1',contype='0',conaffinity='0',group='2')
    snack=E.SubElement(world,'body',name='snack',pos='0 0 0.1')
    E.SubElement(snack,'freejoint',name='snack_free')
    s=c['snack']
    E.SubElement(snack,'geom',name='snack_collision',type='box',size=vec(np.array(s['size'])/2),mass=str(s['mass_kg']),friction=vec(s['friction']),rgba='.72 .43 .12 1',condim='6')
    # Sealed golden edges and a pale printed panel, visual-only and rigidly part of the packet.
    sx,sy,sz=s['size']
    E.SubElement(snack,'geom',type='box',pos=vec([0,0,sz/2+.0001]),size=vec([sx*.32,sy*.35,.0001]),rgba='.36 .20 .07 1',contype='0',conaffinity='0',mass='0',group='2')
    for f in (-1,1):
        E.SubElement(snack,'geom',type='box',pos=vec([f*sx*.44,0,0]),size=vec([sx*.06,sy/2,sz*.51]),rgba='.95 .64 .14 1',contype='0',conaffinity='0',mass='0',group='2')
    # Printed packet bands; visual geometry cannot support or grasp the object.
    for x in np.linspace(-sx*.25,sx*.25,7):
        E.SubElement(snack,'geom',type='box',pos=vec([x,0,sz/2+.00025]),size=vec([sx*.008,sy*.28,.0001]),rgba='.72 .56 .32 1',contype='0',conaffinity='0',mass='0',group='2')
    return E.tostring(root,encoding='unicode')

def load_scene(path):
    c=json.loads(Path(path).read_text())
    # Recursively reject invalid floating point JSON, then validate physical scalars.
    def finite(v):
        if isinstance(v,dict): return all(finite(x) for x in v.values())
        if isinstance(v,list): return all(finite(x) for x in v)
        return not isinstance(v,float) or np.isfinite(v)
    if not finite(c): raise ValueError('nonfinite_scene')
    solver = c.get('contact_solver', {})
    allowed = {'iterations', 'tolerance', 'noslip_iterations', 'noslip_tolerance'}
    if not isinstance(solver, dict) or set(solver) - allowed:
        raise ValueError('unsupported_contact_solver_option')
    for name, value in solver.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError('invalid_contact_solver_value')
        if name.endswith('iterations') and (not isinstance(value, int) or (name == 'iterations' and value == 0)):
            raise ValueError('invalid_contact_solver_iterations')
    if min(c['snack']['size'])<=0 or c['snack']['mass_kg']<=0 or c['timestep_s']<=0 or c['render_fps']<=0:
        raise ValueError('invalid_physical_configuration')
    return c
