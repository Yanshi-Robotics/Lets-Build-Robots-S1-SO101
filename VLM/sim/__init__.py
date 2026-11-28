"""Optional CPU MuJoCo backend. No device access or policy inference."""
import os

def dependencies(renderer=None):
    renderer=renderer or {'software_threads':2,'mesa_vendor_file':'/usr/share/glvnd/egl_vendor.d/50_mesa.json'}
    os.environ['LP_NUM_THREADS']=str(renderer['software_threads'])
    os.environ['MUJOCO_GL']='egl'
    os.environ['PYOPENGL_PLATFORM']='egl'
    os.environ['LIBGL_ALWAYS_SOFTWARE']='1'
    os.environ['MESA_LOADER_DRIVER_OVERRIDE']='llvmpipe'
    os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']=renderer['mesa_vendor_file']
