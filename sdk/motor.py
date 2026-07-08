import time
import numpy as np


class MotorController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._robot = sdk.robot
        self._import_robot_sdk = sdk._import_robot_sdk
        self._robot_connected = lambda: sdk._robot_connected

    def _check_connected(self):
        if not self._robot_connected():
            raise RuntimeError("Robot not connected")

    def get_motor_indices(self):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        arm_motor_index = [getattr(EtherCAT_Motor_Index, f'MOTOR_LEFT_ARM_{idx+1}') for idx in range(8)] \
                         + [getattr(EtherCAT_Motor_Index, f'MOTOR_RIGHT_ARM_{idx+1}') for idx in range(8)]
        waist_motor_index = [EtherCAT_Motor_Index.MOTOR_LIFT, EtherCAT_Motor_Index.MOTOR_WAIST_DOWN, EtherCAT_Motor_Index.MOTOR_WAIST_UP]
        head_motor_index = [EtherCAT_Motor_Index.MOTOR_HEAD_DOWN, EtherCAT_Motor_Index.MOTOR_HEAD_UP]
        motor_index = arm_motor_index + waist_motor_index + head_motor_index

        return arm_motor_index, waist_motor_index, head_motor_index, motor_index

    def get_joint_position(self, motor_index):
        self._check_connected()

        joint_position = np.zeros(len(motor_index))
        for idx, motor_idx in enumerate(motor_index):
            ret, st = self._robot.getMotorState(motor_idx)
            if ret:
                joint_position[idx] = st.Position_Actual
        return joint_position

    def set_motor_low(self, motor_idx, pos=None):
        self._check_connected()

        _, _, Motor_Control, _, _, _, _ = self._import_robot_sdk()
        mc = Motor_Control()
        if pos is not None:
            mc.Position = pos
        self._robot.setMotorControl_low(motor_idx, mc)

    def move_to_target_joint(self, target_joint, duration=2.0):
        self._check_connected()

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
                self.set_motor_low(motor_idx, pos=float(interpolated_positions[idx]))

            time.sleep(duration / steps)

    def switch_control_mode(self, mode: str):
        self._check_connected()

        _, MotorControlMode, _, _, _, _, _ = self._import_robot_sdk()

        mode_map = {
            "high_level": MotorControlMode.HIGH_LEVEL,
            "low_level": MotorControlMode.LOW_LEVEL,
            "gravity_compensation": MotorControlMode.GRAVITY_COMPENSATION_LEVEL
        }

        if mode not in mode_map:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {list(mode_map.keys())}")

        return self._robot.switchControlMode(mode_map[mode])

    def get_current_mode(self):
        self._check_connected()
        return self._robot.getCurrentMode()