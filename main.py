import cv2
import numpy as np
import time
from sdk import ZerithSDK


def main():
    sdk = ZerithSDK()

    try:
        print("[*] 正在连接相机服务...")
        sdk.connect_camera()
        print("[*] 相机连接成功！")

        print("\n[*] 开始捕获三个相机图像 (按 ESC 或 Q 退出)...")
        
        window_names = ["Head Camera (rs/cam_high)", "Left Wrist Camera (rs/cam_left_wrist)", "Right Wrist Camera (rs/cam_right_wrist)"]
        
        for win_name in window_names:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 640, 480)

        while True:
            start_time = time.time()
            
            try:
                head_rgb, _ = sdk.capture_rgbd()
                left_wrist_rgb, _ = sdk.capture_left_wrist_rgbd()
                right_wrist_rgb, _ = sdk.capture_right_wrist_rgbd()

                cv2.imshow(window_names[0], head_rgb)
                cv2.imshow(window_names[1], left_wrist_rgb)
                cv2.imshow(window_names[2], right_wrist_rgb)

                elapsed = time.time() - start_time
                fps = 1.0 / elapsed if elapsed > 0 else 0
                print(f"\r[*] FPS: {fps:.1f}", end="", flush=True)

            except Exception as e:
                print(f"\r[-] 捕获图像失败: {e}", end="", flush=True)

            key = cv2.waitKey(1)
            if key == 27 or key == ord('q'):
                print("\n[*] 用户退出")
                break

    except Exception as e:
        print(f"\n[-] 错误: {e}")
    finally:
        print("\n[*] 清理资源...")
        cv2.destroyAllWindows()
        sdk.close()
        print("[*] 完成")


if __name__ == "__main__":
    main()