import cv2
import numpy as np
import time
from sdk import ZerithSDK


def main():
    sdk = ZerithSDK()
    target_fps = 30
    frame_interval = 1.0 / target_fps

    try:
        print("[*] 正在连接相机服务...")
        sdk.connect_camera()
        print("[*] 相机连接成功！")

        print("[*] 正在连接机器人...")
        sdk.connect_robot()
        print("[*] 机器人连接成功！")

        print("[*] 初始化机器人...")
        sdk.init_robot("high_level")
        print("[*] 机器人初始化成功！")

        print("\n[*] 开始捕获三个相机图像 (按 ESC 或 Q 退出)...")

        window_names = ["Head Camera (rs/cam_high)", "Left Wrist Camera (rs/cam_left_wrist)", "Right Wrist Camera (rs/cam_right_wrist)"]

        for win_name in window_names:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 640, 480)

        frame_count = 0
        image_captured = False

        while True:
            frame_start = time.time()

            try:
                head_rgb, _ = sdk.capture_rgbd()
                left_wrist_rgb, _ = sdk.capture_left_wrist_rgbd()
                right_wrist_rgb, _ = sdk.capture_right_wrist_rgbd()

                cv2.imshow(window_names[0], head_rgb)
                cv2.imshow(window_names[1], left_wrist_rgb)
                cv2.imshow(window_names[2], right_wrist_rgb)

                frame_count += 1
                fps = frame_count / (time.time() - frame_start) if frame_start > 0 else 0
                print(f"\r[*] Frame: {frame_count}, FPS: {fps:.1f}", end="", flush=True)

                if not image_captured and frame_count >= target_fps:
                    print("\n[*] 已采集30帧，开始关闭左右夹爪...")
                    sdk.close_gripper("left")
                    print("[*] 左夹爪已关闭")
                    sdk.close_gripper("right")
                    print("[*] 右夹爪已关闭")
                    image_captured = True

            except Exception as e:
                print(f"\r[-] 捕获图像失败: {e}", end="", flush=True)

            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                print("\n[*] 用户退出")
                break

            elapsed = time.time() - frame_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    except Exception as e:
        print(f"\n[-] 错误: {e}")
    finally:
        print("\n[*] 清理资源...")
        cv2.destroyAllWindows()
        sdk.close()
        print("[*] 完成")


if __name__ == "__main__":
    main()