class ChassisController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._robot = sdk.robot
        self._import_robot_sdk = sdk._import_robot_sdk
        self._robot_connected = lambda: sdk._robot_connected

    def _check_connected(self):
        if not self._robot_connected():
            raise RuntimeError("Robot not connected")

    def move_direct(self, speed_x: float, speed_yaw: float) -> bool:
        self._check_connected()

        _, _, _, _, _, _, _ = self._import_robot_sdk()

        return self._robot.setChassis_high(speed_x, speed_yaw)

    def stop(self) -> bool:
        return self.move_direct(0.0, 0.0)