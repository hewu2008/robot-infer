import argparse
import logging
import time

import h5py
import numpy as np

from sdk import ZerithSDK


def load_init_joint(hdf_path, frame_idx):
    """Load initial joint position from HDF5 file."""
    with h5py.File(hdf_path, "r") as root:
        arm = np.asarray(root["/observation/state/arm/position"][frame_idx], dtype=np.float32)
        effector = np.asarray(root["/observation/state/effector/position"][frame_idx], dtype=np.float32)
        waist = np.asarray(root["/observation/state/waist/position"][frame_idx], dtype=np.float32)
        head = np.asarray(root["/observation/state/head/position"][frame_idx], dtype=np.float32)
        base = np.asarray(root["/observation/state/base/velocity"][frame_idx], dtype=np.float32)

    return np.concatenate(
        [
            arm[:7],
            effector[:-1],
            arm[7:],
            effector[-1:],
            waist,
            head,
            base,
        ],
        axis=0,
    ).astype(np.float32)


def fit_joint_dim(joint, target_dim):
    """Fit joint array to target dimension."""
    joint = np.asarray(joint, dtype=np.float32)
    if len(joint) >= target_dim:
        return joint[:target_dim]
    pad_width = target_dim - len(joint)
    return np.pad(joint, (0, pad_width), mode="constant", constant_values=0.0)


def extract_actions_from_hdf5(root):
    """Extract action arrays from HDF5 file."""
    arm_end_pos = root['/action/end/position'][()]
    effector_pos = root['/action/effector/position'][()]
    waist_pos = root['/action/waist/position'][()]
    head_pos = root['/action/head/position'][()]
    base_vel = root['/action/base/velocity'][()]

    return {
        'arm_end_pos': arm_end_pos,
        'effector_pos': effector_pos,
        'waist_pos': waist_pos,
        'head_pos': head_pos,
        'base_vel': base_vel,
    }


def get_motor_indices(sdk):
    """Get motor indices mapping."""
    _, _, _, EtherCAT_Motor_Index, _, _, _ = sdk._import_robot_sdk()
    
    arm_motor_index = [eval(f'EtherCAT_Motor_Index.MOTOR_LEFT_ARM_{idx+1}') for idx in range(8)] \
                     + [eval(f'EtherCAT_Motor_Index.MOTOR_RIGHT_ARM_{idx+1}') for idx in range(8)]
    waist_motor_index = [EtherCAT_Motor_Index.MOTOR_LIFT, EtherCAT_Motor_Index.MOTOR_WAIST_DOWN, EtherCAT_Motor_Index.MOTOR_WAIST_UP]
    head_motor_index = [EtherCAT_Motor_Index.MOTOR_HEAD_DOWN, EtherCAT_Motor_Index.MOTOR_HEAD_UP]
    motor_index = arm_motor_index + waist_motor_index + head_motor_index
    
    return arm_motor_index, waist_motor_index, head_motor_index, motor_index


def get_joint_position(sdk, motor_index):
    """Get current joint positions."""
    joint_position = np.zeros(len(motor_index))
    for idx, motor_idx in enumerate(motor_index):
        ret, st = sdk.robot.getMotorState(motor_idx)
        if ret:
            joint_position[idx] = st.Position_Actual
    return joint_position


def send_motor(sdk, idx, pos=None):
    """Send motor position command."""
    _, _, Motor_Control, _, _, _, _ = sdk._import_robot_sdk()
    mc = Motor_Control()
    if pos is not None:
        mc.Position = pos
    sdk.robot.setMotorControl_low(idx, mc)


def move_to_target_joint(sdk, target_joint, motor_index, inter_time=2.0):
    """Move robot to target joint positions with interpolation."""
    logging.info("Moving to target pose...")
    
    current_joint_positions = get_joint_position(sdk, motor_index)
    target_joint_positions = fit_joint_dim(target_joint, len(motor_index))
    
    steps = 1000
    
    for step in range(steps):
        alpha = (step + 1) / steps
        interpolated_positions = (1 - alpha) * current_joint_positions + alpha * target_joint_positions
        
        for idx, motor_idx in enumerate(motor_index):
            send_motor(sdk, motor_idx, pos=float(interpolated_positions[idx]))
        
        time.sleep(inter_time / steps)
    
    logging.info("Reached target pose.")


def execute_action_frame(sdk, actions, step_idx):
    """Execute a single action frame from HDF5 data."""
    arm_end_pos = actions['arm_end_pos'][step_idx]
    effector_pos = actions['effector_pos'][step_idx]
    waist_pos = actions['waist_pos'][step_idx]
    head_pos = actions['head_pos'][step_idx]
    base_vel = actions['base_vel'][step_idx]

    left_arm_pos = arm_end_pos[:3].tolist()
    left_arm_quat = arm_end_pos[3:7].tolist()
    right_arm_pos = arm_end_pos[7:10].tolist()
    right_arm_quat = arm_end_pos[10:14].tolist()

    gripper_left = float(effector_pos[0])
    gripper_right = float(effector_pos[1])

    chassis_speed_x = float(base_vel[0])
    chassis_speed_yaw = float(base_vel[1])

    waist_z = float(waist_pos[0])
    waist_pitch = float(waist_pos[1])
    waist_yaw = float(waist_pos[2]) if len(waist_pos) > 2 else 0.0

    head_yaw = float(head_pos[0])
    head_pitch = float(head_pos[1]) if len(head_pos) > 1 else 0.0

    sdk.set_arm_direct("left", left_arm_pos, left_arm_quat)
    sdk.set_arm_direct("right", right_arm_pos, right_arm_quat)

    sdk.control_gripper("left", gripper_left)
    sdk.control_gripper("right", gripper_right)

    sdk.move_chassis(chassis_speed_x, chassis_speed_yaw)

    if hasattr(sdk.robot, 'setWaist_high'):
        _, _, _, _, _, ArmPose, ArmEndPose = sdk._import_robot_sdk()
        waist_pose = ArmPose()
        waist_pose.x = 0.0
        waist_pose.y = 0.0
        waist_pose.z = waist_z
        waist_pose.roll = 0.0
        waist_pose.pitch = waist_pitch
        waist_pose.yaw = waist_yaw
        end_pose = sdk.robot.armPoseToArmEndPose(waist_pose)
        sdk.robot.setWaist_high(end_pose)

    if hasattr(sdk.robot, 'setHead_high'):
        _, _, _, _, _, ArmPose, ArmEndPose = sdk._import_robot_sdk()
        head_pose = ArmPose()
        head_pose.x = 0.0
        head_pose.y = 0.0
        head_pose.z = 0.0
        head_pose.roll = 0.0
        head_pose.pitch = head_pitch
        head_pose.yaw = head_yaw
        end_pose = sdk.robot.armPoseToArmEndPose(head_pose)
        sdk.robot.setHead_high(end_pose)


def main():
    parser = argparse.ArgumentParser(description='Replay HDF5 recorded actions on robot')
    parser.add_argument('--hdf_path', type=str, required=True, help='Path to HDF5 file')
    parser.add_argument('--max_steps', type=int, default=0, help='Max steps to replay (0=all)')
    parser.add_argument('--fps', type=int, default=30, help='Frame rate for replay')
    parser.add_argument('--init_frame_idx', type=int, default=0, help='Initial frame index')
    parser.add_argument('--post_init_sleep', type=float, default=1.0, help='Sleep time after init move')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    with h5py.File(args.hdf_path, "r") as root:
        num_steps = root["/observation/state/arm/position"].shape[0]
        max_steps = min(num_steps, args.max_steps) if args.max_steps > 0 else num_steps
        frame_idx = min(max(args.init_frame_idx, 0), num_steps - 1)
        logging.info(f"Found {num_steps} steps in HDF5, will replay {max_steps} steps at {args.fps} FPS")
        logging.info(f"Initial frame index: {frame_idx}")

        actions = extract_actions_from_hdf5(root)
        logging.info(f"Action arrays loaded:")
        logging.info(f"  arm_end_pos: shape={actions['arm_end_pos'].shape}")
        logging.info(f"  effector_pos: shape={actions['effector_pos'].shape}")
        logging.info(f"  waist_pos: shape={actions['waist_pos'].shape}")
        logging.info(f"  head_pos: shape={actions['head_pos'].shape}")
        logging.info(f"  base_vel: shape={actions['base_vel'].shape}")

        sdk = ZerithSDK()

        try:
            logging.info("Connecting to robot...")
            sdk.connect_robot()
            logging.info("Robot connected successfully!")

            _, MotorControlMode, _, _, _, _, _ = sdk._import_robot_sdk()
            
            arm_motor_index, waist_motor_index, head_motor_index, motor_index = get_motor_indices(sdk)
            
            logging.info("Switching to gravity compensation mode for initialization...")
            sdk.robot.switchControlMode(MotorControlMode.GRAVITY_COMPENSATION_LEVEL)
            logging.info(f"Current mode: {sdk.robot.getCurrentMode()}")

            logging.info("Initializing robot...")
            sdk.robot.robot_init()
            logging.info("Robot initialized successfully!")

            target_joint = load_init_joint(args.hdf_path, frame_idx)
            logging.info(f"Target joint shape: {target_joint.shape}, motor_num: {len(motor_index)}")
            
            move_to_target_joint(sdk, target_joint, motor_index)
            
            time.sleep(args.post_init_sleep)

            logging.info("Switching to high level mode for replay...")
            sdk.robot.switchControlMode(MotorControlMode.HIGH_LEVEL)
            logging.info(f"Current mode: {sdk.robot.getCurrentMode()}")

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
            logging.info("Stopping chassis...")
            sdk.move_chassis(0.0, 0.0)
            time.sleep(0.5)
            logging.info("Cleaning up...")
            sdk.disconnect_robot()
            logging.info("Done")


if __name__ == "__main__":
    main()