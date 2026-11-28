"""Native MuJoCo display of snapshots; GUI input never reaches live physics."""
import math
import os

import numpy as np


class SnapshotViewer:
    def __init__(self, world):
        # Force the desktop GLX context to Mesa as well as the existing EGL renderer.
        os.environ['__GLX_VENDOR_LIBRARY_NAME'] = 'mesa'
        import mujoco.viewer
        self.world = world
        self.mj = world.mj
        # Separate model AND data: viewer.sync can apply GUI edits to both.
        self.model = self.mj.MjModel.from_xml_path(str(world.evidence.root / 'scene.xml'))
        self.data = self.mj.MjData(self.model)
        self._copy_snapshot()
        self.handle = mujoco.viewer.launch_passive(
            self.model, self.data, show_left_ui=False, show_right_ui=False)
        camera = world.c['cameras']['side']
        offset = np.asarray(camera['pos']) - np.asarray(camera['lookat'])
        with self.handle.lock():
            self.handle.cam.lookat[:] = camera['lookat']
            self.handle.cam.distance = float(np.linalg.norm(offset))
            self.handle.cam.azimuth = math.degrees(math.atan2(offset[1], offset[0]))
            self.handle.cam.elevation = -math.degrees(math.atan2(offset[2], np.linalg.norm(offset[:2])))
        world.evidence.event('native_viewer_opened', kind_detail='isolated_snapshot_display',
                             physical_input_enabled=False)

    def _copy_snapshot(self):
        state = self.world.snapshot()
        for name in ('qpos', 'qvel', 'ctrl'):
            getattr(self.data, name)[:] = state[name]
        self.data.time = state['sim_time_s']
        self.data.xfrc_applied[:] = 0
        self.data.qfrc_applied[:] = 0
        self.mj.mj_forward(self.model, self.data)

    def update(self):
        if not self.handle.is_running():
            return False
        with self.handle.lock():
            self._copy_snapshot()
        self.handle.sync()
        return True

    def close(self):
        self.handle.close()
