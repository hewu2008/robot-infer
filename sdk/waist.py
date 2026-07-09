import time
from typing import Tuple


class WaistController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._robot = sdk.robot
        self._import_robot_sdk = sdk._import_robot_sdk
        self._robot_connected = lambda: sdk._robot_connected

    def _check_connected(self):
        if not self._robot_connected():
            raise RuntimeError("Robot not connected")

    def get_state(self) -> Tuple[float, float, float]:
        self._check_connected()

        _, _, _, EtherCAT_Motor_Index, _, _, _ = self._import_robot_sdk()

        z = 0.0
        pitch = 0.0
        yaw = 0.0

        ret, st_lift = self._robot.getMotorState(EtherCAT_Motor_Index.MOTOR_LIFT)
        if ret:
            z = st_lift.Position_Actual

        ret, st_down = self._robot.getMotorState(EtherCAT_Motor_Index.MOTOR_WAIST_DOWN)
        if ret:
            pitch = st_down.Position_Actual

        ret, st_up = self._robot.getMotorState(EtherCAT_Motor_Index.MOTOR_WAIST_UP)
        if ret:
            yaw = st_up.Position_Actual

        return z, pitch, yaw

    def move_direct(self, z: float, pitch: float, yaw: float = 0.0):
        self._check_connected()

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        waist_pose = ArmPose()
        waist_pose.x = 0.0
        waist_pose.y = 0.0
        waist_pose.z = z
        waist_pose.roll = 0.0
        waist_pose.pitch = pitch
        waist_pose.yaw = yaw

        end_pose = self._robot.armPoseToArmEndPose(waist_pose)
        self._robot.setWaist_high(end_pose)

    def move(self, z: float, pitch: float, yaw: float = 0.0, duration: float = 4.0):
        self._check_connected()

        _, _, _, _, _, ArmPose, ArmEndPose = self._import_robot_sdk()

        cur_z, cur_pitch, cur_yaw = self.get_state()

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

            end_pose = self._robot.armPoseToArmEndPose(waist_pose)
            self._robot.setWaist_high(end_pose)
            time.sleep(dt)

    def set_waist_low(self, waist_id: int, position: float = None, speed: float = None,
                      torque: float = None, kp: float = None, kd: float = None) -> bool:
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

        return self._robot.setWaist_low(waist_id, mc)