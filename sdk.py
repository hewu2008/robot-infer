import os
import sys
import time
import numpy as np
import h5py

_root_dir = os.path.abspath(os.path.dirname(__file__))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)
_lib_dir = os.path.join(_root_dir, 'lib')
if _lib_dir not in sys.path:
    sys.path.insert(0, _lib_dir)

from typing import Tuple, List, Optional, Any, Union
from scipy.spatial.transform import Rotation as R, Slerp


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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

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
        """连接相机服务"""
        if self._camera_started:
            return True
        CameraClient = self._import_camera_client()
        self.camera_client = CameraClient(grpc_target=self.grpc_target)
        self.camera_client.start()
        self._camera_started = True
        return True

    def disconnect_camera(self) -> bool:
        """断开相机连接"""
        if self.camera_client and self._camera_started:
            self.camera_client.stop()
            self._camera_started = False
            self.camera_client = None
        return True

    def capture_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        捕获默认相机(头部相机)的RGB和深度图像

        Returns:
            (rgb_bgr, depth_m): tuple of numpy arrays
                - rgb_bgr: BGR格式的彩色图像, shape (H, W, 3), dtype uint8
                - depth_m: 深度图像(米), shape (H, W), dtype float32
        """
        return self.capture_camera_rgbd(self.camera_name, max_retries, timeout_ms)

    def capture_camera_rgbd(self, camera_name: str, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        捕获指定相机的RGB和深度图像

        Args:
            camera_name: 相机名称
            max_retries: 最大重试次数
            timeout_ms: 每次重试间隔(毫秒)

        Returns:
            (rgb_bgr, depth_m): tuple of numpy arrays
                - rgb_bgr: BGR格式的彩色图像, shape (H, W, 3), dtype uint8
                - depth_m: 深度图像(米), shape (H, W), dtype float32
        """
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
        """
        捕获左手腕相机的RGB和深度图像

        Returns:
            (rgb_bgr, depth_m): tuple of numpy arrays
                - rgb_bgr: BGR格式的彩色图像, shape (H, W, 3), dtype uint8
                - depth_m: 深度图像(米), shape (H, W), dtype float32
        """
        return self.capture_camera_rgbd(self.left_wrist_camera, max_retries, timeout_ms)

    def capture_right_wrist_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        捕获右手腕相机的RGB和深度图像

        Returns:
            (rgb_bgr, depth_m): tuple of numpy arrays
                - rgb_bgr: BGR格式的彩色图像, shape (H, W, 3), dtype uint8
                - depth_m: 深度图像(米), shape (H, W), dtype float32
        """
        return self.capture_camera_rgbd(self.right_wrist_camera, max_retries, timeout_ms)

    def get_wrist_camera_pose(self, arm: str) -> Tuple[List[float], List[float]]:
        """
        获取手腕相机相对位姿

        Args:
            arm: "left" 或 "right"

        Returns:
            (position, rotation): tuple of lists
                - position: [x, y, z] (米)
                - rotation: [qx, qy, qz, qw] (四元数)
        """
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
        """
        获取左手腕相机相对位姿

        Returns:
            (position, rotation): tuple of lists
                - position: [x, y, z] (米)
                - rotation: [qx, qy, qz, qw] (四元数)
        """
        return self.get_wrist_camera_pose("left")

    def get_right_wrist_camera_pose(self) -> Tuple[List[float], List[float]]:
        """
        获取右手腕相机相对位姿

        Returns:
            (position, rotation): tuple of lists
                - position: [x, y, z] (米)
                - rotation: [qx, qy, qz, qw] (四元数)
        """
        return self.get_wrist_camera_pose("right")

    def get_camera_intrinsics(self) -> CameraIntrinsics:
        """获取相机内参"""
        return self.intrinsics

    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics):
        """设置相机内参"""
        self.intrinsics = intrinsics

    def connect_robot(self) -> bool:
        """连接机器人"""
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
        """断开机器人连接"""
        if self.robot and self._robot_connected:
            if hasattr(self.robot, "robot_deinit"):
                self.robot.robot_deinit()
            self._robot_connected = False
            self.robot = None
        return True

    def init_robot(self, mode: str = "high_level") -> bool:
        """初始化机器人"""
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
        """反初始化机器人"""
        if self.robot and hasattr(self.robot, "robot_deinit"):
            return self.robot.robot_deinit()
        return True

    def switch_control_mode(self, mode: str) -> bool:
        """
        切换机器人控制模式

        Args:
            mode: "high_level", "low_level", 或 "gravity_compensation"

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, MotorControlMode, _, _, _, _, _ = self._import_robot_sdk()

        mode_map = {
            "high_level": MotorControlMode.HIGH_LEVEL,
            "low_level": MotorControlMode.LOW_LEVEL,
            "gravity_compensation": MotorControlMode.GRAVITY_COMPENSATION_LEVEL
        }

        if mode not in mode_map:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {list(mode_map.keys())}")

        return self.robot.switchControlMode(mode_map[mode])

    def get_current_mode(self) -> str:
        """获取当前控制模式"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")
        return str(self.robot.getCurrentMode())

    def get_motor_indices(self):
        """获取电机索引映射"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        arm_motor_index = [getattr(EtherCAT_Motor_Index, f'MOTOR_LEFT_ARM_{idx+1}') for idx in range(8)] \
                         + [getattr(EtherCAT_Motor_Index, f'MOTOR_RIGHT_ARM_{idx+1}') for idx in range(8)]
        waist_motor_index = [EtherCAT_Motor_Index.MOTOR_LIFT, EtherCAT_Motor_Index.MOTOR_WAIST_DOWN, EtherCAT_Motor_Index.MOTOR_WAIST_UP]
        head_motor_index = [EtherCAT_Motor_Index.MOTOR_HEAD_DOWN, EtherCAT_Motor_Index.MOTOR_HEAD_UP]
        motor_index = arm_motor_index + waist_motor_index + head_motor_index

        return arm_motor_index, waist_motor_index, head_motor_index, motor_index

    def get_joint_position(self, motor_index) -> np.ndarray:
        """获取当前关节位置"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        joint_position = np.zeros(len(motor_index))
        for idx, motor_idx in enumerate(motor_index):
            ret, st = self.robot.getMotorState(motor_idx)
            if ret:
                joint_position[idx] = st.Position_Actual
        return joint_position

    def set_motor_low(self, motor_idx, pos: float):
        """
        低级控制：设置单个电机位置

        Args:
            motor_idx: 电机索引
            pos: 目标位置
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, Motor_Control, _, _, _, _ = self._import_robot_sdk()
        mc = Motor_Control()
        mc.Position = pos
        self.robot.setMotorControl_low(motor_idx, mc)

    def move_to_target_joint(self, target_joint: np.ndarray, duration: float = 2.0):
        """
        关节空间插值移动到目标关节位置（仅在 gravity_compensation 模式下可用）

        Args:
            target_joint: 目标关节向量
            duration: 运动持续时间 (秒)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, _, _ = self._import_robot_sdk()

        _, _, _, motor_index = self.get_motor_indices()

        current_joint_positions = self.get_joint_position(motor_index)

        target_joint_positions = np.asarray(target_joint, dtype=np.float32)
        if len(target_joint_positions) >= len(motor_index):
            target_joint_positions = target_joint_positions[:len(motor_index)]
        else:
            pad_width = len(motor_index) - len(target_joint_positions)
            target_joint_positions = np.pad(target_joint_positions, (0, pad_width), mode="constant", constant_values=0.0)

        steps = 1000

        for step in range(steps):
            alpha = (step + 1) / steps
            interpolated_positions = (1 - alpha) * current_joint_positions + alpha * target_joint_positions

            for idx, motor_idx in enumerate(motor_index):
                self.set_motor_low(motor_idx, float(interpolated_positions[idx]))

            time.sleep(duration / steps)

    def get_waist_state(self):
        """获取当前腰部位姿"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        z = 0.0
        pitch = 0.0
        yaw = 0.0

        ret, st_lift = self.robot.getMotorState(EtherCAT_Motor_Index.MOTOR_LIFT)
        if ret:
            z = st_lift.Position_Actual

        ret, st_down = self.robot.getMotorState(EtherCAT_Motor_Index.MOTOR_WAIST_DOWN)
        if ret:
            pitch = st_down.Position_Actual

        ret, st_up = self.robot.getMotorState(EtherCAT_Motor_Index.MOTOR_WAIST_UP)
        if ret:
            yaw = st_up.Position_Actual

        return z, pitch, yaw

    def get_head_state(self):
        """获取当前头部位姿"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        yaw = 0.0
        pitch = 0.0

        ret, st_down = self.robot.getMotorState(EtherCAT_Motor_Index.MOTOR_HEAD_DOWN)
        if ret:
            yaw = st_down.Position_Actual

        ret, st_up = self.robot.getMotorState(EtherCAT_Motor_Index.MOTOR_HEAD_UP)
        if ret:
            pitch = st_up.Position_Actual

        return yaw, pitch

    def get_gripper_state(self, arm: str) -> float:
        """获取当前夹爪位置"""
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        motor_index = EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8 if arm == "left" else EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8

        ret, st = self.robot.getMotorState(motor_index)
        if ret:
            return st.Position_Actual
        return 0.0

    def move_waist(self, z: float, pitch: float, yaw: float = 0.0, duration: float = 2.0):
        """
        插值移动腰部到目标位姿

        Args:
            z: 目标腰部高度 (米)
            pitch: 目标俯仰角 (弧度)
            yaw: 目标偏航角 (弧度)
            duration: 运动持续时间 (秒)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        cur_z, cur_pitch, cur_yaw = self.get_waist_state()

        steps = int(duration * 500)
        dt = 1.0 / 500

        for i in range(1, steps + 1):
            ratio = i / steps

            waist_pose = ArmPose()
            waist_pose.x = 0.0
            waist_pose.y = 0.0
            waist_pose.z = cur_z + (z - cur_z) * ratio
            waist_pose.roll = 0.0
            waist_pose.pitch = cur_pitch + (pitch - cur_pitch) * ratio
            waist_pose.yaw = cur_yaw + (yaw - cur_yaw) * ratio

            end_pose = self.robot.armPoseToArmEndPose(waist_pose)
            self.robot.setWaist_high(end_pose)
            time.sleep(dt)

    def move_head(self, yaw: float, pitch: float = 0.0, duration: float = 2.0):
        """
        插值移动头部到目标位姿

        Args:
            yaw: 目标偏航角 (弧度)
            pitch: 目标俯仰角 (弧度)
            duration: 运动持续时间 (秒)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        cur_yaw, cur_pitch = self.get_head_state()

        steps = int(duration * 500)
        dt = 1.0 / 500

        for i in range(1, steps + 1):
            ratio = i / steps

            head_pose = ArmPose()
            head_pose.x = 0.0
            head_pose.y = 0.0
            head_pose.z = 0.0
            head_pose.roll = 0.0
            head_pose.pitch = cur_pitch + (pitch - cur_pitch) * ratio
            head_pose.yaw = cur_yaw + (yaw - cur_yaw) * ratio

            end_pose = self.robot.armPoseToArmEndPose(head_pose)
            self.robot.setHead_high(end_pose)
            time.sleep(dt)

    def move_gripper(self, arm: str, position: float, duration: float = 2.0):
        """
        插值移动夹爪到目标位置

        Args:
            arm: "left" 或 "right"
            position: 目标夹爪位置
            duration: 运动持续时间 (秒)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        cur_pos = self.get_gripper_state(arm)

        steps = int(duration * 500)
        dt = 1.0 / 500

        for i in range(1, steps + 1):
            ratio = i / steps
            interp_pos = cur_pos + (position - cur_pos) * ratio
            self.control_gripper(arm, interp_pos)
            time.sleep(dt)

    def move_to_init_pose(self, hdf_path, frame_idx=0, duration=2.0):
        """
        在 high_level 模式下移动到 HDF5 记录的初始位姿

        Args:
            hdf_path: HDF5 文件路径
            frame_idx: 初始帧索引
            duration: 运动持续时间 (秒)
        """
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

        self.move_arm_to_pose("left", left_arm_pos, left_arm_quat, duration=duration)
        self.move_arm_to_pose("right", right_arm_pos, right_arm_quat, duration=duration)

        self.move_waist(waist_z, waist_pitch, waist_yaw, duration=duration)
        self.move_head(head_yaw, head_pitch, duration=duration)

        self.move_gripper("left", gripper_left, duration=duration)
        self.move_gripper("right", gripper_right, duration=duration)

    def set_waist_direct(self, z: float, pitch: float, yaw: float = 0.0):
        """
        直接设置腰部位姿（无插值）

        Args:
            z: 腰部高度 (米)
            pitch: 俯仰角 (弧度)
            yaw: 偏航角 (弧度)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        waist_pose = ArmPose()
        waist_pose.x = 0.0
        waist_pose.y = 0.0
        waist_pose.z = z
        waist_pose.roll = 0.0
        waist_pose.pitch = pitch
        waist_pose.yaw = yaw

        end_pose = self.robot.armPoseToArmEndPose(waist_pose)
        self.robot.setWaist_high(end_pose)

    def set_head_direct(self, yaw: float, pitch: float = 0.0):
        """
        直接设置头部位姿（无插值）

        Args:
            yaw: 偏航角 (弧度)
            pitch: 俯仰角 (弧度)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        head_pose = ArmPose()
        head_pose.x = 0.0
        head_pose.y = 0.0
        head_pose.z = 0.0
        head_pose.roll = 0.0
        head_pose.pitch = pitch
        head_pose.yaw = yaw

        end_pose = self.robot.armPoseToArmEndPose(head_pose)
        self.robot.setHead_high(end_pose)

    def move_chassis(self, speed_x: float, speed_yaw: float, duration: float = 0.0,
                     step_interval: float = 0.2) -> bool:
        """
        控制底盘移动

        Args:
            speed_x: 线速度 (m/s), 正值前进
            speed_yaw: 角速度 (rad/s), 正值左转
            duration: 持续时间 (秒), 0表示持续移动直到下一次指令
            step_interval: 指令发送间隔 (秒)

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        if duration > 0:
            start_time = time.time()
            while time.time() - start_time < duration:
                self.robot.setChassis_high(speed_x, speed_yaw)
                time.sleep(step_interval)
            self.robot.setChassis_high(0.0, 0.0)
        else:
            self.robot.setChassis_high(speed_x, speed_yaw)

        return True

    def stop_chassis(self) -> bool:
        """停止底盘"""
        if not self._robot_connected:
            return True
        try:
            current_mode = self.get_current_mode()
            if "HIGH_LEVEL" not in current_mode:
                return True
            return self.move_chassis(0.0, 0.0)
        except Exception:
            return True

    def move_arm(self, arm: str, position: List[float], rotation: List[float],
                 duration: float = 4.0, rate_hz: int = 500) -> bool:
        """
        控制手臂移动到目标位姿

        Args:
            arm: "left" 或 "right"
            position: 目标位置 [x, y, z] (米)
            rotation: 目标四元数 [qx, qy, qz, qw]
            duration: 运动持续时间 (秒)
            rate_hz: 控制频率 (Hz)

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        current_pos, current_quat = self.get_arm_state(arm)

        steps = int(duration * rate_hz)
        dt = 1.0 / rate_hz

        key_rots = R.from_quat([current_quat, rotation])
        slerp = Slerp([0, 1], key_rots)

        for i in range(1, steps + 1):
            ratio = i / steps

            x = current_pos[0] + (position[0] - current_pos[0]) * ratio
            y = current_pos[1] + (position[1] - current_pos[1]) * ratio
            z = current_pos[2] + (position[2] - current_pos[2]) * ratio

            interp_quat = slerp(ratio).as_quat()

            target_pose = ArmEndPose()
            target_pose.position = [x, y, z]
            target_pose.rotation = [interp_quat[0], interp_quat[1], interp_quat[2], interp_quat[3]]

            self.robot.setArm_high(arm_enum, target_pose)
            time.sleep(dt)

        return True

    def set_arm_direct(self, arm: str, position: List[float], rotation: List[float]) -> bool:
        """
        直接控制手臂到目标位姿（无插值，用于实时策略控制）

        Args:
            arm: "left" 或 "right"
            position: 目标位置 [x, y, z] (米)
            rotation: 目标四元数 [qx, qy, qz, qw]

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        target_pose = ArmEndPose()
        target_pose.position = position
        target_pose.rotation = rotation

        return self.robot.setArm_high(arm_enum, target_pose)

    def move_arm_to_pose(self, arm: str, position: List[float], rotation: List[float],
                         duration: float = 2.0) -> bool:
        """
        使用高层接口控制手臂移动到目标位姿（自动插值）

        Args:
            arm: "left" 或 "right"
            position: 目标位置 [x, y, z] (米)
            rotation: 目标四元数 [qx, qy, qz, qw]
            duration: 运动持续时间 (秒)

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        target_pose = ArmEndPose()
        target_pose.position = [position[0], position[1], position[2]]
        target_pose.rotation = [rotation[0], rotation[1], rotation[2], rotation[3]]

        return self.robot.setArmMove_high(arm_enum, target_pose, duration=duration, block=True)

    def move_arm_to_relative(self, arm: str, relative_position: List[float],
                             relative_rotation: List[float] = None,
                             duration: float = 4.0, rate_hz: int = 500) -> bool:
        """
        控制手臂相对于当前位置移动

        Args:
            arm: "left" 或 "right"
            relative_position: 相对位移 [dx, dy, dz] (米)
            relative_rotation: 相对四元数变化 [dqx, dqy, dqz, dqw], None表示保持旋转
            duration: 运动持续时间 (秒)
            rate_hz: 控制频率 (Hz)

        Returns:
            bool: 是否成功
        """
        current_pos, current_quat = self.get_arm_state(arm)

        target_pos = [
            current_pos[0] + relative_position[0],
            current_pos[1] + relative_position[1],
            current_pos[2] + relative_position[2]
        ]

        target_quat = relative_rotation if relative_rotation is not None else current_quat

        return self.move_arm(arm, target_pos, target_quat, duration, rate_hz)

    def control_gripper(self, arm: str, position: float, is_hold_torque: bool = True) -> bool:
        """
        控制夹爪

        Args:
            arm: "left" 或 "right"
            position: 夹爪位置 (0.0=张开, 1.5=闭合, 具体值取决于硬件)
            is_hold_torque: 是否保持扭矩

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, Motor_Control, EtherCAT_Motor_Index, ArmAction, _, _ = self._import_robot_sdk()

        motor_index = EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8 if arm == "left" else EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8

        cmd = Motor_Control()
        cmd.Position = position

        return self.robot.setGripper_high(motor_index, cmd, is_hold_torque)

    def open_gripper(self, arm: str) -> bool:
        """张开夹爪"""
        return self.control_gripper(arm, 0.0)

    def close_gripper(self, arm: str) -> bool:
        """闭合夹爪"""
        return self.control_gripper(arm, 1.5)

    def set_waist(self, z: float, pitch: float, cur_z: float = 0.0, cur_pitch: float = 0.0,
                   duration: float = 2.0, rate_hz: int = 500) -> bool:
        """
        控制腰部高度和俯仰角

        Args:
            z: 目标腰部高度 (米)
            pitch: 目标俯仰角 (弧度)
            cur_z: 当前腰部高度 (米), 默认0.0
            cur_pitch: 当前俯仰角 (弧度), 默认0.0
            duration: 运动持续时间 (秒)
            rate_hz: 控制频率 (Hz)

        Returns:
            bool: 是否成功
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        steps = int(duration * rate_hz)
        dt = 1.0 / rate_hz

        for i in range(1, steps + 1):
            ratio = i / steps

            waist_pose = ArmPose()
            waist_pose.x = 0.0
            waist_pose.y = 0.0
            waist_pose.z = cur_z + (z - cur_z) * ratio
            waist_pose.roll = 0.0
            waist_pose.pitch = cur_pitch + (pitch - cur_pitch) * ratio
            waist_pose.yaw = 0.0

            end_pose = self.robot.armPoseToArmEndPose(waist_pose)
            self.robot.setWaist_high(end_pose)
            time.sleep(dt)

        return True

    def get_arm_state(self, arm: str) -> Tuple[List[float], List[float]]:
        """
        获取手臂末端位姿

        Args:
            arm: "left" 或 "right"

        Returns:
            (position, rotation): tuple of lists
                - position: [x, y, z] (米)
                - rotation: [qx, qy, qz, qw] (四元数)
        """
        if not self._robot_connected:
            raise RuntimeError("Robot not connected")

        _, _, _, _, ArmAction, _, _ = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        ok, arm_state = self.robot.getHandRelative(arm_enum)

        if not ok:
            raise RuntimeError(f"Failed to get {arm} arm state")

        position = getattr(arm_state, "position", None)
        rotation = getattr(arm_state, "rotation", None)

        if position is None or rotation is None:
            raise RuntimeError(f"Invalid {arm} arm state data")

        return position, rotation

    def get_head_camera_pose(self) -> Tuple[List[float], List[float]]:
        """
        获取头部相机相对位姿

        Returns:
            (position, rotation): tuple of lists
                - position: [x, y, z] (米)
                - rotation: [qx, qy, qz, qw] (四元数)
        """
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
        """获取机器人信息"""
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
        """获取电池状态"""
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
        """获取IMU数据"""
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
        """检查机器人连接状态"""
        return self._robot_connected

    def is_camera_connected(self) -> bool:
        """检查相机连接状态"""
        return self._camera_started

    def close(self):
        """关闭所有连接"""
        self.disconnect_camera()
        self.disconnect_robot()