import os
import sys
import time

from typing import Tuple, List, Optional, Any, Union
from scipy.spatial.transform import Rotation as R, Slerp

_root_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
_lib_dir = os.path.join(_root_dir, 'lib')
if _lib_dir not in sys.path:
    sys.path.insert(0, _lib_dir)


class CameraIntrinsics:
    def __init__(self, fx: float, fy: float, ppx: float, ppy: float, width: int = 640, height: int = 480):
        self.fx = fx
        self.fy = fy
        self.ppx = ppx
        self.ppy = ppy
        self.width = width
        self.height = height

    @property
    def K(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.ppx],
            [0.0, self.fy, self.ppy],
            [0.0, 0.0, 1.0]
        ])


class RobotPartBase:
    def __init__(self, sdk):
        self._sdk = sdk

    @property
    def _robot(self):
        return self._sdk.robot

    @property
    def _robot_connected(self):
        return self._sdk._robot_connected

    def _import_robot_sdk(self):
        return self._sdk._import_robot_sdk()

    def _check_connected(self):
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")


class ZerithSDK:
    DEFAULT_GRPC_TARGET = "localhost:50051"
    DEFAULT_CAMERA_NAME = "rs/cam_high"
    DEFAULT_LEFT_WRIST_CAMERA = "rs/cam_left_wrist"
    DEFAULT_RIGHT_WRIST_CAMERA = "rs/cam_right_wrist"
    DEFAULT_INTRINSICS = CameraIntrinsics(607.62, 608.40, 329.68, 243.36, 640, 480)

    def __init__(self, grpc_target: str = DEFAULT_GRPC_TARGET,
                 camera_name: str = DEFAULT_CAMERA_NAME,
                 left_wrist_camera: str = DEFAULT_LEFT_WRIST_CAMERA,
                 right_wrist_camera: str = DEFAULT_RIGHT_WRIST_CAMERA,
                 robot_udp_url: Optional[str] = None):
        self.grpc_target = grpc_target
        self.camera_name = camera_name
        self.left_wrist_camera = left_wrist_camera
        self.right_wrist_camera = right_wrist_camera
        self.robot_udp_url = robot_udp_url
        self.camera_client = None
        self.robot = None
        self._robot_connected = False
        self._camera_started = False
        self.intrinsics = ZerithSDK.DEFAULT_INTRINSICS

        self._arm = None
        self._gripper = None
        self._waist = None
        self._head = None
        self._chassis = None
        self._motor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def arm(self):
        if self._arm is None:
            from .arm import ArmController
            self._arm = ArmController(self)
        return self._arm

    @property
    def gripper(self):
        if self._gripper is None:
            from .gripper import GripperController
            self._gripper = GripperController(self)
        return self._gripper

    @property
    def waist(self):
        if self._waist is None:
            from .waist import WaistController
            self._waist = WaistController(self)
        return self._waist

    @property
    def head(self):
        if self._head is None:
            from .head import HeadController
            self._head = HeadController(self)
        return self._head

    @property
    def chassis(self):
        if self._chassis is None:
            from .chassis import ChassisController
            self._chassis = ChassisController(self)
        return self._chassis

    @property
    def motor(self):
        if self._motor is None:
            from .motor import MotorController
            self._motor = MotorController(self)
        return self._motor

    def _import_camera_client(self):
        import sys
        import os
        lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
        if lib_path not in sys.path:
            sys.path.insert(0, lib_path)
        proto_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proto")
        if proto_path not in sys.path:
            sys.path.insert(0, proto_path)
        try:
            from camera_client import CameraClient
            return CameraClient
        except ImportError as e:
            import platform
            py_version = platform.python_version()
            raise RuntimeError(
                f"camera_client module not found. "
                f"Current Python version: {py_version}. "
                f"The .so file is compiled for Python 3.10. "
                f"Ensure using Python 3.10 environment. "
                f"Error: {e}"
            )

    def _import_robot_sdk(self):
        import sys
        import os
        lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
        if lib_path not in sys.path:
            sys.path.insert(0, lib_path)
        try:
            from lib_h1_sdk_python import (
                H1Robot, MotorControlMode, Motor_Control,
                EtherCAT_Motor_Index, ArmAction, ArmPose, ArmEndPose
            )
            return H1Robot, MotorControlMode, Motor_Control, EtherCAT_Motor_Index, ArmAction, ArmPose, ArmEndPose
        except ImportError as e:
            import platform
            py_version = platform.python_version()
            raise RuntimeError(
                f"lib_h1_sdk_python module not found. "
                f"Current Python version: {py_version}. "
                f"The .so file is compiled for Python 3.10. "
                f"Ensure using Python 3.10 environment. "
                f"Error: {e}"
            )

    def connect_camera(self) -> bool:
        if self._camera_started:
            return True
        CameraClient = self._import_camera_client()
        self.camera_client = CameraClient(grpc_target=self.grpc_target)
        self.camera_client.start()
        self._camera_started = True
        return True

    def disconnect_camera(self) -> bool:
        if self.camera_client and self._camera_started:
            self.camera_client.stop()
            self._camera_started = False
            self.camera_client = None
        return True

    def capture_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_camera_rgbd(self.camera_name, max_retries, timeout_ms)

    def capture_camera_rgbd(self, camera_name: str, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        if not self._camera_started:
            self.connect_camera()

        for _ in range(max_retries):
            depth_data = self.camera_client.get_latest_depth(camera_name)
            color_data = self.camera_client.get_latest_frame(camera_name)

            if depth_data is not None and color_data is not None:
                depth_raw_mm, _ = depth_data
                color_raw, _ = color_data

                depth_m = depth_raw_mm.astype(np.float32) / 1000.0

                return color_raw, depth_m

            time.sleep(timeout_ms / 1000.0)

        raise TimeoutError(f"Failed to capture RGBD data from {camera_name} after {max_retries} retries")

    def capture_left_wrist_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_camera_rgbd(self.left_wrist_camera, max_retries, timeout_ms)

    def capture_right_wrist_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_camera_rgbd(self.right_wrist_camera, max_retries, timeout_ms)

    def get_wrist_camera_pose(self, arm: str) -> Tuple[List[float], List[float]]:
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, ArmAction, _, _ = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        ok, cam_state = self.robot.getHandCameraRelative(arm_enum)

        if not ok:
            raise RuntimeError(f"Failed to get {arm} wrist camera pose")

        position = getattr(cam_state, "position", None)
        rotation = getattr(cam_state, "rotation", None)

        if position is None or rotation is None:
            raise RuntimeError(f"Invalid {arm} wrist camera state data")

        return position, rotation

    def get_left_wrist_camera_pose(self) -> Tuple[List[float], List[float]]:
        return self.get_wrist_camera_pose("left")

    def get_right_wrist_camera_pose(self) -> Tuple[List[float], List[float]]:
        return self.get_wrist_camera_pose("right")

    def get_camera_intrinsics(self) -> CameraIntrinsics:
        return self.intrinsics

    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics):
        self.intrinsics = intrinsics

    def connect_robot(self) -> bool:
        if self._robot_connected:
            return True

        H1Robot, _, _, _, _, _, _ = self._import_robot_sdk()

        if self.robot_udp_url:
            self.robot = H1Robot(self.robot_udp_url)
        else:
            self.robot = H1Robot()

        if not self.robot.robot_connect():
            raise RuntimeError("Failed to connect to robot")

        self._robot_connected = True
        return True

    def disconnect_robot(self) -> bool:
        if self.robot and self._robot_connected:
            if hasattr(self.robot, "robot_deinit"):
                self.robot.robot_deinit()
            self._robot_connected = False
            self.robot = None
        return True

    def init_robot(self, mode: str = "high_level") -> bool:
        if not self._robot_connected:
            self.connect_robot()

        _, MotorControlMode, _, _, _, _, _ = self._import_robot_sdk()

        mode_map = {
            "high_level": MotorControlMode.HIGH_LEVEL,
            "low_level": MotorControlMode.LOW_LEVEL,
            "gravity_compensation": MotorControlMode.GRAVITY_COMPENSATION_LEVEL
        }

        if mode not in mode_map:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {list(mode_map.keys())}")

        if not self.robot.switchControlMode(mode_map[mode]):
            raise RuntimeError(f"Failed to switch to {mode} mode")

        if not self.robot.robot_init():
            raise RuntimeError("Failed to initialize robot")

        return True

    def deinit_robot(self) -> bool:
        if self.robot and hasattr(self.robot, "robot_deinit"):
            return self.robot.robot_deinit()
        return True

    def get_arm_state(self, arm: str) -> Tuple[List[float], List[float]]:
        return self.arm.get_state(arm)

    def get_head_camera_pose(self) -> Tuple[List[float], List[float]]:
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        ok, cam_state = self.robot.getHeadCameraRelative()

        if not ok:
            raise RuntimeError("Failed to get head camera pose")

        position = getattr(cam_state, "position", None)
        rotation = getattr(cam_state, "rotation", None)

        if position is None or rotation is None:
            raise RuntimeError("Invalid head camera state data")

        return position, rotation

    def get_robot_info(self) -> dict:
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        ok, info = self.robot.getRobotInfo()

        if not ok:
            raise RuntimeError("Failed to get robot info")

        return {
            "robot_name": getattr(info, "robot_name", ""),
            "robot_type": getattr(info, "robot_type", ""),
            "firmware_version": getattr(info, "firmware_version", ""),
            "hardware_version": getattr(info, "hardware_version", ""),
            "software_version": getattr(info, "software_version", ""),
            "manufacturer": getattr(info, "manufacturer", "")
        }

    def get_power_state(self) -> dict:
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        ok, state = self.robot.getPowerChargeState()

        if not ok:
            raise RuntimeError("Failed to get power state")

        return {
            "status": getattr(state, "status", 0),
            "temperature": getattr(state, "temperature", 0),
            "soc": getattr(state, "soc", 0)
        }

    def get_imu_data(self) -> dict:
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        ok, data = self.robot.getIMU_State()

        if not ok:
            raise RuntimeError("Failed to get IMU data")

        return {
            "rpy": getattr(data, "rpy", []),
            "omega": getattr(data, "omega", []),
            "error_flag": getattr(data, "error_flag", 0)
        }

    def is_robot_connected(self) -> bool:
        return self._robot_connected

    def is_camera_connected(self) -> bool:
        return self._camera_started

    def move_to_init_pose(self, hdf_path, frame_idx=0, duration=2.0):
        import h5py
        import numpy as np

        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        with h5py.File(hdf_path, "r") as root:
            arm_end_pos = root['/observation/state/end/position'][frame_idx]
            effector_pos = root['/observation/state/effector/position'][frame_idx]
            waist_pos = root['/observation/state/waist/position'][frame_idx]
            head_pos = root['/observation/state/head/position'][frame_idx]

        left_arm_pos = arm_end_pos[:3].tolist()
        left_arm_quat = arm_end_pos[3:7].tolist()
        right_arm_pos = arm_end_pos[7:10].tolist()
        right_arm_quat = arm_end_pos[10:14].tolist()

        gripper_left = float(effector_pos[0])
        gripper_right = float(effector_pos[1])

        waist_z = float(waist_pos[0])
        waist_pitch = float(waist_pos[1])
        waist_yaw = float(waist_pos[2]) if len(waist_pos) > 2 else 0.0

        head_yaw = float(head_pos[0])
        head_pitch = float(head_pos[1]) if len(head_pos) > 1 else 0.0

        self.arm.move_to_pose("left", left_arm_pos, left_arm_quat, duration=duration)
        self.arm.move_to_pose("right", right_arm_pos, right_arm_quat, duration=duration)

        self.waist.move(waist_z, waist_pitch, waist_yaw, duration=duration)
        self.head.move(head_yaw, head_pitch, duration=duration)

        self.gripper.move("left", gripper_left, duration=duration)
        self.gripper.move("right", gripper_right, duration=duration)

    def close(self):
        self.disconnect_camera()
        self.disconnect_robot()

import numpy as np