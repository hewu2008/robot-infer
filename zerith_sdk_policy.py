import argparse
import logging
import os
import time

import cv2
import numpy as np
import websockets.sync.client

from sdk import ZerithSDK
from msgpack_numpy import Packer, unpackb

TARGET_SIZE = 256


class WebsocketClientPolicy:
    def __init__(self, host: str = "0.0.0.0", port=None, api_key=None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self):
        return self._server_metadata

    def _wait_for_server(self):
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    ping_interval=None,
                    close_timeout=10
                )
                metadata = unpackb(conn.recv())
                return conn, metadata
            except (ConnectionRefusedError, Exception) as e:
                logging.info(f"Still waiting for server... (Error: {e})")
                time.sleep(5)

    def infer(self, obs):
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)


def save_video(obs_list, save_path, fps=15, video_names=None):
    if not obs_list:
        logging.warning("No observations to save")
        return

    if video_names is None:
        video_names = [
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ]

    first_obs = obs_list[0]
    target_size = None

    for name in video_names:
        if name in first_obs:
            h, w = first_obs[name].shape[:2]
            target_size = (w, h)
            break

    if target_size is None:
        logging.warning("No valid images found in observations")
        return

    logging.info(f"Saving video: {len(obs_list)} frames, {target_size}, fps={fps}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (target_size[0] * len(video_names), target_size[1]))

    for obs in obs_list:
        images = []
        for name in video_names:
            if name in obs:
                img = obs[name]
                if img.shape[:2] != (target_size[1], target_size[0]):
                    img = cv2.resize(img, target_size)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                images.append(img)
            else:
                images.append(np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8))
        final_frame = np.hstack(images)
        out.write(final_frame)

    out.release()
    logging.info(f"Video saved to: {save_path}")


def execute_action(sdk: ZerithSDK, actions: np.ndarray):
    """
    Execute action to control robot using low-level motor control.
    
    Args:
        sdk: ZerithSDK instance
        action: action data containing joint positions
            - waist: z, pitch, yaw = 3
            - arm joints: left (7 joints) + right (7 joints) = 14 joints
            - gripper: left + right = 2
    """
    if actions.size == 0:
        return

    waist_z = float(actions[0]) if len(actions) > 0 else 0.0
    waist_pitch = float(actions[1]) if len(actions) > 1 else 0.0
    waist_yaw = float(actions[2]) if len(actions) > 2 else 0.0

    left_arm_joints = actions[3:10].tolist()
    right_arm_joints = actions[10:17].tolist()

    gripper_left = float(actions[17]) if len(actions) > 17 else 0.0
    gripper_right = float(actions[18]) if len(actions) > 18 else 0.0

    sdk.motor.set_joint_position(sdk.motor.get_waist_motor_indices(), [waist_z, waist_pitch, waist_yaw], interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("left"), left_arm_joints, interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("right"), right_arm_joints, interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("left"), [gripper_left], interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("right"), [gripper_right], interpolate_steps=0)


def resize_and_pad(image, target_size=256):
    """
    Resize image while maintaining aspect ratio and pad to target size
    
    Args:
        image: input image (H, W, 3)
        target_size: target size (default 256)
        
    Returns:
        padded image of shape (target_size, target_size, 3)
    """
    h, w = image.shape[:2]
    
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    
    return padded


def get_camera_obs(sdk: ZerithSDK):
    """
    Get images from three cameras via SDK
    
    Args:
        sdk: ZerithSDK instance
        
    Returns:
        dict: observation containing three camera images
    """
    head_rgb, _ = sdk.camera.capture_head_rgbd()
    left_wrist_rgb, _ = sdk.camera.capture_left_wrist_rgbd()
    right_wrist_rgb, _ = sdk.camera.capture_right_wrist_rgbd()

    head_rgb_rgb = cv2.cvtColor(head_rgb, cv2.COLOR_BGR2RGB)
    left_wrist_rgb_rgb = cv2.cvtColor(left_wrist_rgb, cv2.COLOR_BGR2RGB)
    right_wrist_rgb_rgb = cv2.cvtColor(right_wrist_rgb, cv2.COLOR_BGR2RGB)

    head_rgb_rgb = resize_and_pad(head_rgb_rgb, 256)
    left_wrist_rgb_rgb = resize_and_pad(left_wrist_rgb_rgb, 256)
    right_wrist_rgb_rgb = resize_and_pad(right_wrist_rgb_rgb, 256)

    return {
        "observation.images.cam_high": head_rgb_rgb,
        "observation.images.cam_left_wrist": left_wrist_rgb_rgb,
        "observation.images.cam_right_wrist": right_wrist_rgb_rgb,
    }


def main():
    parser = argparse.ArgumentParser(description='Zerith VA WebSocket Client with SDK (Low-Level Motor Control)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--port', type=int, default=8000, help='Server port')
    parser.add_argument('--save_root', type=str, default='./runtime/results', help='Save root directory')
    parser.add_argument('--task_name', type=str, default='place_block', help='Task name')
    parser.add_argument('--hdf_path', type=str, required=True, help='Path to HDF5 file')
    parser.add_argument('--init_frame_idx', type=int, default=0, help='Initial frame index')
    parser.add_argument('--post_init_sleep', type=float, default=1.0, help='Sleep time after init move')
    parser.add_argument('--prompt', type=str, default='The robot picks up the screw and inserts it into the hole.', help='Task prompt')
    parser.add_argument('--num_iterations', type=int, default=10, help='Number of iterations')
    parser.add_argument('--fps', type=int, default=30, help='Frame rate (frames per second)')
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)

    logging.info(f"Connecting to Zerith VA server at {args.host}:{args.port}")
    policy_on_device = WebsocketClientPolicy(host=args.host, port=args.port)

    sdk = ZerithSDK()
    
    logging.info("Connecting to camera service...")
    sdk.connect_camera()
    logging.info("Camera connected successfully!")

    logging.info("Connecting to robot...")
    sdk.connect_robot()
    logging.info("Robot connected successfully!")

    logging.info("Initializing robot in low level mode...")
    sdk.init_robot("low_level")
    logging.info(f"Current mode: {sdk.motor.get_current_mode()}")
    logging.info("Robot initialized successfully!")

    with h5py.File(args.hdf_path, "r") as root:
        frame_idx = min(max(args.init_frame_idx, 0), root["/observation/state/arm/position"].shape[0] - 1)
        logging.info(f"Moving to initial pose from frame {frame_idx}...")

        arm_joint_pos = root['/observation/state/arm/position'][frame_idx]
        left_arm_joints = arm_joint_pos[:7].tolist()
        right_arm_joints = arm_joint_pos[7:14].tolist()

        effector_pos = root['/observation/state/effector/position'][frame_idx]
        gripper_left = float(effector_pos[0])
        gripper_right = float(effector_pos[1])

        waist_pos = root['/observation/state/waist/position'][frame_idx]
        waist_z = float(waist_pos[0])
        waist_pitch = float(waist_pos[1])
        waist_yaw = float(waist_pos[2]) if len(waist_pos) > 2 else 0.0

        head_pos = root['/observation/state/head/position'][frame_idx]
        head_yaw = float(head_pos[0])
        head_pitch = float(head_pos[1]) if len(head_pos) > 1 else 0.0

        sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("left"), left_arm_joints)
        sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("right"), right_arm_joints)
        sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("left"), [gripper_left])
        sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("right"), [gripper_right])
        sdk.motor.set_joint_position(sdk.motor.get_waist_motor_indices(), [waist_z, waist_pitch, waist_yaw])
        sdk.motor.set_joint_position(sdk.motor.get_head_motor_indices(), [head_yaw, head_pitch])

    logging.info(f"Waiting {args.post_init_sleep}s for initial pose to stabilize...")
    time.sleep(args.post_init_sleep)

    prompt = [args.prompt]

    policy_on_device.infer(dict(reset=True, prompt=prompt))
    logging.info(f"Sent reset with prompt: {args.prompt}")

    first_obs = get_camera_obs(sdk)
    logging.info(f"First observation captured: cam_high={first_obs['observation.images.cam_high'].shape}")

    full_obs_list = []
    key_frame_list = []
    first = True

    for i in range(args.num_iterations):
        if first:
            obs_frames = [first_obs, first_obs]
        else:
            obs_frames = [first_obs]
        
        ret = policy_on_device.infer(dict(obs=obs_frames, prompt=prompt))
        action = ret.get('action', np.array([]))
        
        if action.size == 0:
            logging.warning(f"Iteration {i+1}: No action returned")
            break
        
        logging.info(f"Iteration {i+1}/{args.num_iterations}: Action shape = {action.shape}")

        frame_duration = 1.0 / args.fps
        start_idx = 1 if first else 0

        for frame_idx in range(start_idx, action.shape[1]):
            for action_idx in range(action.shape[2]):
                cycle_start = time.time()
                
                actions = action[:, frame_idx, action_idx]
                logging.debug(f"  Executing action frame={frame_idx}, idx={action_idx}, shape={actions.shape}")

                execute_action(sdk, actions)

                current_obs = get_camera_obs(sdk)

                if (action_idx + 1) % (action.shape[2] // 4) == 0:
                    full_obs_list.append(current_obs)
                    key_frame_list.append(current_obs)
                
                cycle_elapsed = time.time() - cycle_start
                if cycle_elapsed < frame_duration:
                    time.sleep(frame_duration - cycle_elapsed)

        first = False

        if key_frame_list:
            first_obs = key_frame_list[-1]
            full_action = np.zeros((30, action.shape[1], action.shape[2]), dtype=np.float32)
            used_action_channel_ids = list(range(11, 14)) + list(range(14, 28)) + list(range(28, 30))
            for i, j in enumerate(used_action_channel_ids):
                full_action[j] = action[i]
            policy_on_device.infer(dict(obs=key_frame_list, compute_kv_cache=True, prompt=prompt, state=full_action))
            key_frame_list = []

    logging.info(f"Testing completed. Total observations: {len(full_obs_list)}")

    video_save_path = os.path.join(args.save_root, args.task_name, f"{args.task_name}.mp4")
    save_video(full_obs_list, video_save_path, fps=30)

    logging.info("Cleaning up resources...")
    sdk.close()
    logging.info("Done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()