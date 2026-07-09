import argparse
import logging
import os
import time

import cv2
import numpy as np

from sdk import ZerithSDK

TARGET_SIZE = 256


def resize_and_pad(image, target_size=256):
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


def capture_camera_frames(sdk: ZerithSDK):
    head_rgb, head_depth = sdk.camera.capture_head_rgbd()
    left_wrist_rgb, left_wrist_depth = sdk.camera.capture_left_wrist_rgbd()
    right_wrist_rgb, right_wrist_depth = sdk.camera.capture_right_wrist_rgbd()

    head_rgb_rgb = cv2.cvtColor(head_rgb, cv2.COLOR_BGR2RGB)
    left_wrist_rgb_rgb = cv2.cvtColor(left_wrist_rgb, cv2.COLOR_BGR2RGB)
    right_wrist_rgb_rgb = cv2.cvtColor(right_wrist_rgb, cv2.COLOR_BGR2RGB)

    head_rgb_rgb = resize_and_pad(head_rgb_rgb, TARGET_SIZE)
    left_wrist_rgb_rgb = resize_and_pad(left_wrist_rgb_rgb, TARGET_SIZE)
    right_wrist_rgb_rgb = resize_and_pad(right_wrist_rgb_rgb, TARGET_SIZE)

    return {
        "head": {
            "rgb": head_rgb_rgb,
            "depth": head_depth
        },
        "left_wrist": {
            "rgb": left_wrist_rgb_rgb,
            "depth": left_wrist_depth
        },
        "right_wrist": {
            "rgb": right_wrist_rgb_rgb,
            "depth": right_wrist_depth
        }
    }


def create_display_frame(frames, show_depth=False):
    images = []
    labels = ["Head Camera", "Left Wrist", "Right Wrist"]
    
    for i, (camera_name, frame_data) in enumerate(frames.items()):
        rgb_img = frame_data["rgb"]
        rgb_img_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        
        if show_depth and frame_data["depth"] is not None:
            depth_img = frame_data["depth"]
            if depth_img.dtype != np.uint8:
                depth_min = np.min(depth_img)
                depth_max = np.max(depth_img)
                if depth_max > depth_min:
                    depth_img = ((depth_img - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
                else:
                    depth_img = np.zeros_like(depth_img, dtype=np.uint8)
            depth_colored = cv2.applyColorMap(depth_img, cv2.COLORMAP_JET)
            depth_colored = resize_and_pad(depth_colored, TARGET_SIZE)
            combined = np.vstack([rgb_img_bgr, depth_colored])
        else:
            combined = rgb_img_bgr
        
        cv2.putText(combined, labels[i], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        images.append(combined)
    
    return np.hstack(images)


def save_frames(frames, save_dir, frame_idx):
    os.makedirs(save_dir, exist_ok=True)
    
    for camera_name, frame_data in frames.items():
        rgb_path = os.path.join(save_dir, f"{camera_name}_rgb_{frame_idx:06d}.png")
        cv2.imwrite(rgb_path, cv2.cvtColor(frame_data["rgb"], cv2.COLOR_RGB2BGR))
        
        if frame_data["depth"] is not None:
            depth_path = os.path.join(save_dir, f"{camera_name}_depth_{frame_idx:06d}.npy")
            np.save(depth_path, frame_data["depth"])
            depth_png_path = os.path.join(save_dir, f"{camera_name}_depth_{frame_idx:06d}.png")
            depth_img = frame_data["depth"]
            if depth_img.dtype != np.uint8:
                depth_min = np.min(depth_img)
                depth_max = np.max(depth_img)
                if depth_max > depth_min:
                    depth_img = ((depth_img - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
                else:
                    depth_img = np.zeros_like(depth_img, dtype=np.uint8)
            depth_colored = cv2.applyColorMap(depth_img, cv2.COLORMAP_JET)
            cv2.imwrite(depth_png_path, depth_colored)


def main():
    parser = argparse.ArgumentParser(description='Zerith Camera Viewer - Real-time camera capture and preview')
    parser.add_argument('--fps', type=int, default=30, help='Frame rate (frames per second)')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save captured frames')
    parser.add_argument('--show_depth', action='store_true', help='Show depth maps alongside RGB images')
    parser.add_argument('--save_video', action='store_true', help='Save preview as video')
    parser.add_argument('--video_path', type=str, default='camera_preview.mp4', help='Output video file path')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    sdk = ZerithSDK()
    
    try:
        logging.info("Connecting to camera service...")
        sdk.camera.connect()
        logging.info("Camera connected successfully!")

        frame_duration = 1.0 / args.fps
        frame_idx = 0
        video_writer = None

        logging.info(f"Starting camera preview at {args.fps} FPS. Press 'q' to quit, 's' to save current frame.")

        while True:
            cycle_start = time.time()

            frames = capture_camera_frames(sdk)
            display_frame = create_display_frame(frames, args.show_depth)

            if args.save_video and video_writer is None:
                h, w = display_frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(args.video_path, fourcc, args.fps, (w, h))

            if video_writer is not None:
                video_writer.write(display_frame)

            cv2.imshow('Zerith Camera Viewer', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logging.info("Quitting...")
                break
            elif key == ord('s') and args.save_dir is not None:
                save_frames(frames, args.save_dir, frame_idx)
                logging.info(f"Frame {frame_idx} saved to {args.save_dir}")

            frame_idx += 1

            cycle_elapsed = time.time() - cycle_start
            if cycle_elapsed < frame_duration:
                time.sleep(frame_duration - cycle_elapsed)

    except KeyboardInterrupt:
        logging.info("Preview interrupted by user")
    except Exception as e:
        logging.error(f"Error during camera preview: {e}", exc_info=True)
    finally:
        if video_writer is not None:
            video_writer.release()
            logging.info(f"Video saved to: {args.video_path}")
        cv2.destroyAllWindows()
        sdk.close()
        logging.info("Done")


if __name__ == "__main__":
    main()