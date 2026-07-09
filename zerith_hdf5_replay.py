import argparse
import logging
import time

import h5py
import numpy as np

from sdk import ZerithSDK


def extract_actions_from_hdf5(root):
    """Extract action arrays from HDF5 file."""
    arm_joint_pos = root['/action/arm/position'][()]
    effector_pos = root['/action/effector/position'][()]
    waist_pos = root['/action/waist/position'][()]
    head_pos = root['/action/head/position'][()]
    base_vel = root['/action/base/velocity'][()]

    return {
        'arm_joint_pos': arm_joint_pos,
        'effector_pos': effector_pos,
        'waist_pos': waist_pos,
        'head_pos': head_pos,
        'base_vel': base_vel,
    }


def execute_action_frame(sdk: ZerithSDK, actions: dict, step_idx: int):
    """Execute a single action frame using low-level motor control."""
    arm_joint_pos = actions['arm_joint_pos'][step_idx]
    effector_pos = actions['effector_pos'][step_idx]
    waist_pos = actions['waist_pos'][step_idx]
    head_pos = actions['head_pos'][step_idx]
    base_vel = actions['base_vel'][step_idx]

    left_arm_joints = arm_joint_pos[:7].tolist()
    right_arm_joints = arm_joint_pos[7:14].tolist()

    gripper_left = float(effector_pos[0])
    gripper_right = float(effector_pos[1])

    waist_z = float(waist_pos[0])
    waist_pitch = float(waist_pos[1])
    waist_yaw = float(waist_pos[2]) if len(waist_pos) > 2 else 0.0

    head_yaw = float(head_pos[0])
    head_pitch = float(head_pos[1]) if len(head_pos) > 1 else 0.0

    sdk.motor.set_joint_position(sdk.motor.get_waist_motor_indices(), [waist_z, waist_pitch, waist_yaw], interpolate_steps=0)

    sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("left"), left_arm_joints, interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_arm_motor_indices("right"), right_arm_joints, interpolate_steps=0)

    sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("left"), [gripper_left], interpolate_steps=0)
    sdk.motor.set_joint_position(sdk.motor.get_effector_motor_indices("right"), [gripper_right], interpolate_steps=0)

    sdk.motor.set_joint_position(sdk.motor.get_head_motor_indices(), [head_yaw, head_pitch], interpolate_steps=0)


def main():
    parser = argparse.ArgumentParser(description='Replay HDF5 recorded actions on robot using low-level motor control')
    parser.add_argument('--hdf_path', type=str, required=True, help='Path to HDF5 file')
    parser.add_argument('--max_steps', type=int, default=0, help='Max steps to replay (0=all)')
    parser.add_argument('--fps', type=int, default=30, help='Frame rate for replay')
    parser.add_argument('--init_frame_idx', type=int, default=0, help='Initial frame index')
    parser.add_argument('--post_init_sleep', type=float, default=1.0, help='Sleep time after init move')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    with h5py.File(args.hdf_path, "r") as root:
        num_steps = root["/observation/state/arm/position"].shape[0]
        max_steps = min(num_steps, args.max_steps) if args.max_steps > 0 else num_steps
        frame_idx = min(max(args.init_frame_idx, 0), num_steps - 1)
        logging.info(f"Found {num_steps} steps in HDF5, will replay {max_steps} steps at {args.fps} FPS")
        logging.info(f"Initial frame index: {frame_idx}")

        actions = extract_actions_from_hdf5(root)
        logging.info(f"Action arrays loaded:")
        logging.info(f"  arm_joint_pos: shape={actions['arm_joint_pos'].shape}")
        logging.info(f"  effector_pos: shape={actions['effector_pos'].shape}")
        logging.info(f"  waist_pos: shape={actions['waist_pos'].shape}")
        logging.info(f"  head_pos: shape={actions['head_pos'].shape}")
        logging.info(f"  base_vel: shape={actions['base_vel'].shape}")

        sdk = ZerithSDK()

        try:
            logging.info("Connecting to robot...")
            sdk.connect_robot()
            logging.info("Robot connected successfully!")

            logging.info("Initializing robot in low level mode...")
            sdk.init_robot("low_level")
            logging.info(f"Current mode: {sdk.motor.get_current_mode()}")
            logging.info("Robot initialized successfully!")

            logging.info(f"Moving to initial pose from frame {frame_idx}...")
            waist_pos = root['/observation/state/waist/position'][frame_idx]
            waist_z = float(waist_pos[0])
            waist_pitch = float(waist_pos[1])
            waist_yaw = float(waist_pos[2]) if len(waist_pos) > 2 else 0.0
            sdk.motor.set_joint_position(sdk.motor.get_waist_motor_indices(), [waist_z, waist_pitch, waist_yaw])

            time.sleep(args.post_init_sleep)

            logging.info("Ready for replay...")

            frame_duration = 1.0 / args.fps
            logging.info(f"Starting replay at {args.fps} FPS (frame duration: {frame_duration:.4f}s)")

            for step_idx in range(max_steps):
                cycle_start = time.time()

                execute_action_frame(sdk, actions, step_idx)

                if step_idx < 5 or (step_idx + 1) % 100 == 0:
                    logging.info(f"Step {step_idx + 1}/{max_steps} completed")

                cycle_elapsed = time.time() - cycle_start
                if cycle_elapsed < frame_duration:
                    time.sleep(frame_duration - cycle_elapsed)

            logging.info("Replay completed successfully!")

        except KeyboardInterrupt:
            logging.info("Replay interrupted by user")
        except Exception as e:
            logging.error(f"Error during replay: {e}", exc_info=True)
        finally:
            logging.info("Cleaning up...")
            sdk.disconnect_robot()
            logging.info("Done")


if __name__ == "__main__":
    main()