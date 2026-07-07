import argparse
import logging
import os
import time
from typing import Dict, Optional, Tuple

import cv2
import imageio
import numpy as np
from typing_extensions import override
import websockets.sync.client
from .msgpack_numpy import Packer, unpackb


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


class WebsocketClientPolicy:
    """Implements the Policy interface by communicating with a Zerith VA server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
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

    @override
    def infer(self, obs: Dict) -> Dict:
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)

    @override
    def reset(self) -> None:
        pass


def main():
    parser = argparse.ArgumentParser(description='Zerith VA WebSocket Client')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--port', type=int, default=8000, help='Server port')
    parser.add_argument('--save_root', type=str, default='./results', help='Save root directory')
    parser.add_argument('--task_name', type=str, default='place_block', help='Task name')
    parser.add_argument('--prompt', type=str, default='The robot picks up the screw and inserts it into the hole.', help='Task prompt')
    parser.add_argument('--test_num', type=int, default=10, help='Number of test iterations')
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)

    logging.info(f"Connecting to Zerith VA server at {args.host}:{args.port}")
    policy_on_device = WebsocketClientPolicy(host=args.host, port=args.port)

    import numpy as np

    prompt = [args.prompt]

    policy_on_device.infer(dict(reset=True, prompt=prompt))
    logging.info(f"Sent reset with prompt: {args.prompt}")

    cam_high = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)
    cam_left_wrist = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)
    cam_right_wrist = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)

    first_obs = {
        "observation.images.cam_high": cam_high,
        "observation.images.cam_left_wrist": cam_left_wrist,
        "observation.images.cam_right_wrist": cam_right_wrist,
    }

    full_obs_list = []
    key_frame_list = []
    first = True

    for i in range(args.test_num):
        if first:
            obs_frames = [first_obs, first_obs]
        else:
            obs_frames = [first_obs]
        ret = policy_on_device.infer(dict(obs=obs_frames, prompt=prompt))
        action = ret.get('action', np.array([]))

        if action.size == 0:
            logging.warning(f"Iteration {i+1}: No action returned")
            break

        logging.info(f"Iteration {i+1}/{args.test_num}: Action shape = {action.shape}")

        assert action.shape[2] % 4 == 0, f"Action shape[2] {action.shape[2]} must be divisible by 4"
        action_per_frame = action.shape[2] // 4
        start_idx = 1 if first else 0

        for frame_idx in range(start_idx, action.shape[1]):
            for action_idx in range(action.shape[2]):
                ee_action = action[:, frame_idx, action_idx]
                logging.debug(f"  Executing action frame={frame_idx}, idx={action_idx}, shape={ee_action.shape}")

                simulated_obs = {
                    "observation.images.cam_high": np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8),
                    "observation.images.cam_left_wrist": np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8),
                    "observation.images.cam_right_wrist": np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8),
                }

                if (action_idx + 1) % action_per_frame == 0:
                    full_obs_list.append(simulated_obs)
                    key_frame_list.append(simulated_obs)

        first = False

        if key_frame_list:
            first_obs = key_frame_list[-1]
            full_action = np.zeros((30, action.shape[1], action.shape[2]), dtype=np.float32)
            used_action_channel_ids = list(range(0, 7)) + list(range(28, 29)) + \
                                      list(range(7, 14)) + list(range(29, 30))
            for i, j in enumerate(used_action_channel_ids):
                full_action[j] = action[i]
            policy_on_device.infer(dict(obs=key_frame_list, compute_kv_cache=True, prompt=prompt, state=full_action))
            key_frame_list = []

    logging.info(f"Testing completed. Total observations: {len(full_obs_list)}")

    video_save_path = os.path.join(args.save_root, args.task_name, f"{args.task_name}.mp4")
    save_video(full_obs_list, video_save_path, fps=30)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
