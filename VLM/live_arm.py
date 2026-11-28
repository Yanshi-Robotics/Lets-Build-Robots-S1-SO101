"""Small process-local adapter; imported/constructed only in explicit live mode."""
from contextlib import contextmanager
from pathlib import Path
import os
import stat
import subprocess
import types

from .geometry import q_from_deg
from so101_arm import Arm


class LiveArm(Arm):
    def __init__(self, live, validate_state, guarded_operation):
        super().__init__(live.port, live.robot_id, live.calibration_dir, p_coefficient=16)
        self.validate_state = validate_state
        self.guarded_operation = guarded_operation

    def connect(self):
        port = Path(self.robot.config.port).resolve(strict=True)
        if not stat.S_ISCHR(port.stat().st_mode):
            raise RuntimeError("serial_port_is_not_a_character_device")
        probe = subprocess.run(["fuser", str(port)], capture_output=True, text=True, check=False)
        if probe.returncode != 1 or probe.stdout.strip() or probe.stderr.strip():
            raise RuntimeError("serial_port_busy_or_ownership_unknown")
        import serial
        import scservo_sdk.port_handler as sdk_port
        original = sdk_port.serial
        proxy = types.SimpleNamespace(**vars(serial))
        def exclusive_serial(*args, **kwargs):
            kwargs["exclusive"] = True
            return serial.Serial(*args, **kwargs)
        proxy.Serial = exclusive_serial
        sdk_port.serial = proxy
        try:
            super().connect()
            # Kernel exclusion also prevents later non-cooperating opens by ordinary users.
            import fcntl
            import termios
            fcntl.ioctl(self.robot.bus.port_handler.ser.fileno(), termios.TIOCEXCL)
            owners = subprocess.run(["fuser", str(port)], capture_output=True, text=True, check=False)
            if owners.returncode != 0 or owners.stderr.strip().rstrip(":") != str(port):
                # fuser's usual stderr is the path heading; other diagnostics are unknown.
                raise RuntimeError("serial_ownership_could_not_be_verified")
            if set(owners.stdout.split()) != {str(os.getpid())}:
                raise RuntimeError("competing_serial_owner")
        except BaseException:
            if self.robot.bus.is_connected:
                self.robot.bus.disconnect(disable_torque=False)
            raise
        finally:
            sdk_port.serial = original

    def hold(self):
        bus = self.robot.bus
        if not bus.is_calibrated:
            raise RuntimeError("calibration_changed_before_unlock")
        present = self.read_deg()
        self.validate_state(q_from_deg(present))
        original = bus.torque_disabled
        @contextmanager
        def enable_only_after_success(*args, **kwargs):
            self.guarded_operation(lambda: bus.disable_torque(*args, **kwargs))
            yield
            # Unlike upstream's finally block, a configuration exception never enables.
            # Stop/shutdown also cancels a successful but still pending unlock.
            self.guarded_operation(lambda: bus.enable_torque(*args, **kwargs))
        self.guarded_operation(lambda: bus.sync_write("Goal_Position", present))
        bus.torque_disabled = enable_only_after_success
        try:
            self.robot.configure()
            self.torque_on = True
        finally:
            bus.torque_disabled = original
