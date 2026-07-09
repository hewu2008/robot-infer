import time
from typing import List


class GripperController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._robot = sdk.robot
        self._import_robot_sdk = sdk._import_robot_sdk
        self._robot_connected = lambda: sdk._robot_connected

    def _check_connected(self):
        if not self._robot_connected():
            raise RuntimeError("Robot not connected")

    def get_state(self, arm: str) -> float:
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        motor_index = EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8 if arm == "left" else EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8

        ret, st = self._robot.getMotorState(motor_index)
        if ret:
            return st.Position_Actual
        return 0.0

    def move_direct(self, arm: str, position: float) -> bool:
        self._check_connected()

        _, _, Motor_Control, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        motor_index = EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8 if arm == "left" else EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8

        mc = Motor_Control()
        mc.Position = position

        return self._robot.setGripper_high(motor_index, mc)

    def open(self, arm: str) -> bool:
        return self.move_direct(arm, 0.0)

    def close(self, arm: str) -> bool:
        return self.move_direct(arm, 0.8)

    def move(self, arm: str, position: float, duration: float = 4.0):
        self._check_connected()

        cur_pos = self.get_state(arm)

        steps = int(duration * 500)
        dt = 1.0 / 500

        for i in range(1, steps + 1):
            ratio = i / steps
            interp_pos = cur_pos + (position - cur_pos) * ratio
            self.move_direct(arm, interp_pos)
            time.sleep(dt)

    def set_gripper_low(self, arm: str, position: float = None, speed: float = None,
                        torque: float = None, kp: float = None, kd: float = None,
                        is_hold_torque: bool = True) -> bool:
        self._check_connected()

        _, _, Motor_Control, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        motor_index = EtherCAT_Motor_Index.MOTOR_LEFT_ARM_8 if arm == "left" else EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_8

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

        return self._robot.setGripper_low(motor_index, mc, is_hold_torque)