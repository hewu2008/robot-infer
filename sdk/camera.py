import time
from typing import Tuple, List, Optional

import numpy as np


class CameraController:
    def __init__(self, sdk):
        self._sdk = sdk
        self._camera_client = None
        self._camera_started = False

    def _import_camera_client(self):
        return self._sdk._import_camera_client()

    def connect(self) -> bool:
        if self._camera_started:
            return True
        CameraClient = self._import_camera_client()
        self._camera_client = CameraClient(grpc_target=self._sdk.grpc_target)
        self._camera_client.start()
        self._camera_started = True
        return True

    def disconnect(self) -> bool:
        if self._camera_client and self._camera_started:
            self._camera_client.stop()
            self._camera_started = False
            self._camera_client = None
        return True

    def capture_rgbd(self, camera_name: str, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        if not self._camera_started:
            self.connect()

        for _ in range(max_retries):
            depth_data = self._camera_client.get_latest_depth(camera_name)
            color_data = self._camera_client.get_latest_frame(camera_name)

            if depth_data is not None and color_data is not None:
                depth_raw_mm, _ = depth_data
                color_raw, _ = color_data

                depth_m = depth_raw_mm.astype(np.float32) / 1000.0

                return color_raw, depth_m

            time.sleep(timeout_ms / 1000.0)

        raise TimeoutError(f"Failed to capture RGBD data from {camera_name} after {max_retries} retries")

    def capture_head_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_rgbd(self._sdk.camera_name, max_retries, timeout_ms)

    def capture_left_wrist_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_rgbd(self._sdk.left_wrist_camera, max_retries, timeout_ms)

    def capture_right_wrist_rgbd(self, max_retries: int = 50, timeout_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        return self.capture_rgbd(self._sdk.right_wrist_camera, max_retries, timeout_ms)

    def get_wrist_camera_pose(self, arm: str) -> Tuple[List[float], List[float]]:
        return self._sdk.get_wrist_camera_pose(arm)

    def get_left_wrist_camera_pose(self) -> Tuple[List[float], List[float]]:
        return self.get_wrist_camera_pose("left")

    def get_right_wrist_camera_pose(self) -> Tuple[List[float], List[float]]:
        return self.get_wrist_camera_pose("right")

    def get_head_camera_pose(self) -> Tuple[List[float], List[float]]:
        return self._sdk.get_head_camera_pose()

    def is_connected(self) -> bool:
        return self._camera_started