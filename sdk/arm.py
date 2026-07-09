import time
from typing import List, Tuple

from scipy.spatial.transform import Rotation as R, Slerp


class ArmController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._robot = sdk.robot
        self._import_robot_sdk = sdk._import_robot_sdk
        self._robot_connected = lambda: sdk._robot_connected

    def _check_connected(self):
        if not self._robot_connected():
            raise RuntimeError("Robot not connected")

    def get_state(self, arm: str) -> Tuple[List[float], List[float]]:
        self._check_connected()

        _, _, _, _, ArmAction, _, _ = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        ok, arm_state = self._robot.getHandRelative(arm_enum)

        if not ok:
            raise RuntimeError(f"Failed to get {arm} arm state")

        position = getattr(arm_state, "position", None)
        rotation = getattr(arm_state, "rotation", None)

        if position is None or rotation is None:
            raise RuntimeError(f"Invalid {arm} arm state data")

        return position, rotation

    def move(self, arm: str, position: List[float], rotation: List[float],
             duration: float = 4.0, rate_hz: int = 500) -> bool:
        self._check_connected()

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        current_pos, current_quat = self.get_state(arm)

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

            self._robot.setArm_high(arm_enum, target_pose)
            time.sleep(dt)

        return True

    def move_direct(self, arm: str, position: List[float], rotation: List[float]) -> bool:
        self._check_connected()

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        target_pose = ArmEndPose()
        target_pose.position = position
        target_pose.rotation = rotation

        return self._robot.setArm_high(arm_enum, target_pose)

    def move(self, arm: str, position: List[float], rotation: List[float],
                     duration: float = 4.0) -> bool:
        self._check_connected()

        _, _, _, _, ArmAction, _, ArmEndPose = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        target_pose = ArmEndPose()
        target_pose.position = position
        target_pose.rotation = rotation

        return self._robot.setArmMove_high(arm_enum, target_pose, duration=duration, block=True)

    def move_to_relative(self, arm: str, relative_position: List[float],
                         relative_rotation: List[float] = None,
                         duration: float = 4.0, rate_hz: int = 500) -> bool:
        current_pos, current_quat = self.get_state(arm)

        target_pos = [
            current_pos[0] + relative_position[0],
            current_pos[1] + relative_position[1],
            current_pos[2] + relative_position[2]
        ]

        target_quat = relative_rotation if relative_rotation is not None else current_quat

        return self.move(arm, target_pos, target_quat, duration, rate_hz)

    def set_arm_low(self, arm: str, motor_id: int, position: float = None, speed: float = None,
                    torque: float = None, kp: float = None, kd: float = None) -> bool:
        self._check_connected()

        _, _, Motor_Control, _, ArmAction, _, _ = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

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

        return self._robot.setArm_low(arm_enum, mc)

    def set_hand_low(self, arm: str, mode: int, control: List[float], speed: List[float]) -> bool:
        self._check_connected()

        _, _, _, _, ArmAction, _, _ = self._import_robot_sdk()

        arm_enum = ArmAction.LEFT_ARM if arm == "left" else ArmAction.RIGHT_ARM

        HandControl = type('HandControl', (), {})
        hc = HandControl()
        hc.hand_mode = mode
        hc.hand_control = control
        hc.hand_speed = speed
        hc.hand_type = 0

        return self._robot.setHand_low(arm_enum, hc)