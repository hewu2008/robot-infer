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

    def get_arm_motor_indices(self, arm: str):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        if arm == "left":
            return [getattr(EtherCAT_Motor_Index, f'MOTOR_LEFT_ARM_{idx+1}') for idx in range(8)]
        elif arm == "right":
            return [getattr(EtherCAT_Motor_Index, f'MOTOR_RIGHT_ARM_{idx+1}') for idx in range(8)]
        else:
            raise ValueError(f"Invalid arm: {arm}. Must be 'left' or 'right'")

    def get_base_motor_indices(self):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        return [EtherCAT_Motor_Index.MOTOR_WHEEL_LEFT, EtherCAT_Motor_Index.MOTOR_WHEEL_RIGHT]

    def get_effector_motor_indices(self, arm: str):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        if arm == "left":
            return [EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8]
        elif arm == "right":
            return [EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8]
        else:
            raise ValueError(f"Invalid arm: {arm}. Must be 'left' or 'right'")

    def get_head_motor_indices(self):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        return [EtherCAT_Motor_Index.MOTOR_HEAD_DOWN, EtherCAT_Motor_Index.MOTOR_HEAD_UP]

    def get_waist_motor_indices(self):
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        return [EtherCAT_Motor_Index.MOTOR_LIFT, EtherCAT_Motor_Index.MOTOR_WAIST_DOWN, EtherCAT_Motor_Index.MOTOR_WAIST_UP]

    def get_all_motor_indices(self):
        self._check_connected()

        return (
            self.get_arm_motor_indices("left"),
            self.get_arm_motor_indices("right"),
            self.get_base_motor_indices(),
            self.get_effector_motor_indices("left"),
            self.get_effector_motor_indices("right"),
            self.get_head_motor_indices(),
            self.get_waist_motor_indices()
        )

    def get_joint_position(self, motor_indices):
        self._check_connected()

        joint_position = np.zeros(len(motor_indices))
        for idx, motor_idx in enumerate(motor_indices):
            ret, st = self._robot.getMotorState(motor_idx)
            if ret:
                joint_position[idx] = st.Position_Actual
        return joint_position

    def get_arm_joint_position(self, arm: str):
        return self.get_joint_position(self.get_arm_motor_indices(arm))

    def get_base_joint_position(self):
        return self.get_joint_position(self.get_base_motor_indices())

    def get_effector_joint_position(self, arm: str):
        return self.get_joint_position(self.get_effector_motor_indices(arm))

    def get_head_joint_position(self):
        return self.get_joint_position(self.get_head_motor_indices())

    def get_waist_joint_position(self):
        return self.get_joint_position(self.get_waist_motor_indices())

    def set_motor_low(self, motor_idx, position=None, speed=None, torque=None, kp=None, kd=None):
        self._check_connected()

        _, _, Motor_Control, _, _, _, _ = self._import_robot_sdk()
        mc = Motor_Control()
        if position is not None:
            mc.Position = position
        if speed is not None:
            mc.Speed = speed
        if torque is not None:
            mc.Torque = torque
        if kp is not None:
            mc.KP = kp
        if kd is not None:
            mc.KD = kd
        self._robot.setMotorControl_low(motor_idx, mc)

    def set_joint_position(self, motor_indices, positions, interpolate_steps=500, duration=2.0):
        self._check_connected()

        positions = np.asarray(positions, dtype=np.float32)
        interpolate_steps = int(interpolate_steps)

        if interpolate_steps > 0:
            current_joint_positions = self.get_joint_position(motor_indices)

            if len(positions) >= len(motor_indices):
                target_joint_positions = positions[:len(motor_indices)]
            else:
                pad_width = len(motor_indices) - len(positions)
                target_joint_positions = np.pad(positions, (0, pad_width), mode="constant", constant_values=0.0)

            dt = duration / interpolate_steps

            for step in range(interpolate_steps):
                alpha = (step + 1) / interpolate_steps
                interpolated_positions = (1 - alpha) * current_joint_positions + alpha * target_joint_positions

                for idx, motor_idx in enumerate(motor_indices):
                    self.set_motor_low(motor_idx, position=float(interpolated_positions[idx]))

                time.sleep(dt)
        else:
            for idx, motor_idx in enumerate(motor_indices):
                if idx < len(positions):
                    self.set_motor_low(motor_idx, position=float(positions[idx]))

    def move_to_target_joint(self, motor_indices, target_joint, duration=2.0, steps=1000):
        self._check_connected()

        current_joint_positions = self.get_joint_position(motor_indices)

        target_joint_positions = np.asarray(target_joint, dtype=np.float32)
        if len(target_joint_positions) >= len(motor_indices):
            target_joint_positions = target_joint_positions[:len(motor_indices)]
        else:
            pad_width = len(motor_indices) - len(target_joint_positions)
            target_joint_positions = np.pad(target_joint_positions, (0, pad_width), mode="constant", constant_values=0.0)

        dt = duration / steps

        for step in range(steps):
            alpha = (step + 1) / steps
            interpolated_positions = (1 - alpha) * current_joint_positions + alpha * target_joint_positions

            for idx, motor_idx in enumerate(motor_indices):
                self.set_motor_low(motor_idx, position=float(interpolated_positions[idx]))

            time.sleep(dt)

    def move_arm_to_target_joint(self, arm: str, target_joint, duration=2.0, steps=1000):
        motor_indices = self.get_arm_motor_indices(arm)
        self.move_to_target_joint(motor_indices, target_joint, duration, steps)

    def move_base_to_target_joint(self, target_joint, duration=2.0, steps=1000):
        motor_indices = self.get_base_motor_indices()
        self.move_to_target_joint(motor_indices, target_joint, duration, steps)

    def move_effector_to_target_joint(self, arm: str, target_joint, duration=2.0, steps=1000):
        motor_indices = self.get_effector_motor_indices(arm)
        self.move_to_target_joint(motor_indices, target_joint, duration, steps)

    def move_head_to_target_joint(self, target_joint, duration=2.0, steps=1000):
        motor_indices = self.get_head_motor_indices()
        self.move_to_target_joint(motor_indices, target_joint, duration, steps)

    def move_waist_to_target_joint(self, target_joint, duration=2.0, steps=1000):
        motor_indices = self.get_waist_motor_indices()
        self.move_to_target_joint(motor_indices, target_joint, duration, steps)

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