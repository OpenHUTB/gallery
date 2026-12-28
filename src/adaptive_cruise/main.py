"""AI-Powered Adaptive Cruise Control (ACC) 统一运行入口。

集成 CARLA 仿真环境（兼容 0.9.13 与 0.9.15）、语义分割 CNN 编码器、
PPO 强化学习策略、YOLOv8 目标检测以及可选的 UFLD 车道线检测。
"""

import argparse
import time
import traceback
from pathlib import Path

import carla
import cv2
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from environment import CarEnv
from lane_detector import LaneDetector


class YOLODetector:
    """YOLOv8 目标检测封装。"""

    def __init__(self, model_path="models/yolov8n.pt", confidence=0.5):
        try:
            model_file = Path(model_path)
            if not model_file.exists():
                print(f"[ERROR] YOLO model file not found at: {model_path}")
                self.initialized = False
                return

            from ultralytics import YOLO

            self.model = YOLO(str(model_file))
            self.conf = confidence
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"[INFO] YOLO detector initialized ({self.device}): {model_file}")
            self.initialized = True
        except Exception as e:
            print(f"[ERROR] Failed to initialize YOLO detector: {e}")
            traceback.print_exc()
            self.initialized = False

    def detect(self, image):
        if not self.initialized or image is None:
            return None
        try:
            # Ultralytics YOLO expects OpenCV BGR ndarray directly and returns BGR in results[0].plot()
            return self.model(image, conf=self.conf, verbose=False)
        except Exception as e:
            print(f"[ERROR] YOLO detection failed: {e}")
            return None

    def process_detections(self, results, image):
        if results is None or not self.initialized:
            return image
        try:
            annotated_img = results[0].plot()
            detections = []
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    cls_name = result.names[cls] if hasattr(result, "names") else f"class_{cls}"
                    detections.append({
                        "name": cls_name,
                        "confidence": conf,
                        "xmin": x1,
                        "ymin": y1,
                        "center_x": (x1 + x2) / 2,
                        "height": y2 - y1,
                    })

            class_counts = {}
            for d in detections:
                class_counts[d["name"]] = class_counts.get(d["name"], 0) + 1
            if class_counts:
                print(f"[DETECTED] {class_counts}")

            vehicles = [d for d in detections if d["name"] in ("car", "truck", "bus")]
            if vehicles:
                vehicles.sort(key=lambda x: x["height"], reverse=True)
                center_x = image.shape[1] / 2
                center_vehicles = [
                    v for v in vehicles if abs(v["center_x"] - center_x) < image.shape[1] * 0.2
                ]
                if center_vehicles:
                    closest = center_vehicles[0]
                    relative_size = closest["height"] / image.shape[0]
                    est_distance = max(5.0, 30.0 * (1.0 - relative_size))
                    print(f"[ACC] Estimated distance to vehicle ahead: {est_distance:.2f}m")
                    cv2.putText(
                        annotated_img,
                        f"Distance: {est_distance:.1f}m",
                        (int(closest["xmin"]), max(15, int(closest["ymin"] - 10))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
            return annotated_img
        except Exception as e:
            print(f"[ERROR] Failed to process detections: {e}")
            return image


def run_inference(
    model_path,
    yolo_weights_path,
    lane_weights_path=None,
    host="localhost",
    port=2000,
    duration=600,
    render=True,
    save_frames_dir=None,
):
    env = None
    step_count = 0
    total_reward = 0.0
    saved_frames = False
    try:
        env = CarEnv(host=host, port=port, show_preview=render)
        env.action_space = spaces.MultiDiscrete([9, 3])

        env.lane_invade_hist = []
        original_lane_data = env.lane_data

        def modified_lane_data(event):
            if hasattr(event, "crossed_lane_markings"):
                for lane_marking in event.crossed_lane_markings:
                    if lane_marking.type == carla.LaneMarkingType.Solid:
                        return original_lane_data(event)
                print("[INFO] Minor lane marking crossed - self-correction allowed")

        env.lane_data = modified_lane_data

        print("[INFO] Initializing environment...")
        obs, _ = env.reset()

        custom_objects = {
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.2,
            "observation_space": env.observation_space,
            "action_space": env.action_space,
        }
        model = PPO.load(model_path, env=env, custom_objects=custom_objects, verbose=1)

        lane_detector = None
        if lane_weights_path and Path(lane_weights_path).exists():
            try:
                lane_detector = LaneDetector(
                    weights_path=str(lane_weights_path),
                    use_gpu=torch.cuda.is_available(),
                )
            except Exception as e:
                print(f"[WARNING] Lane detector initialization failed: {e}")
        else:
            print(
                f"[INFO] UFLD weights not found at '{lane_weights_path}' (optional). "
                "Run 'python download_weights.py' to enable lane overlay."
            )

        yolo_detector = YOLODetector(model_path=str(Path(yolo_weights_path).resolve()), confidence=0.45)

        print("[INFO] Starting ACC inference with perception overlays...")
        total_start_time = time.time()

        window_name = "Self-Driving with Lane and Object Detection"
        if render:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 800, 600)

        while time.time() - total_start_time < duration:
            try:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                total_reward += reward
                step_count += 1

                if hasattr(env, "lead_vehicle") and env.lead_vehicle and getattr(env, "vehicle", None) is not None:
                    try:
                        dist = env.vehicle.get_location().distance(env.lead_vehicle.get_location())
                        print(f"[DISTANCE] Ego-to-Lead: {dist:.2f} meters")
                    except Exception:
                        pass

                need_visual = render or (save_frames_dir is not None and not saved_frames)
                if need_visual and hasattr(env, "rgb_camera_image") and env.rgb_camera_image is not None:
                    display_img = env.rgb_camera_image.copy()

                    if yolo_detector.initialized:
                        detection_results = yolo_detector.detect(display_img)
                        if detection_results is not None:
                            display_img = yolo_detector.process_detections(detection_results, display_img)

                    if lane_detector:
                        try:
                            lane_overlay = lane_detector.detect_lanes(env.rgb_camera_image, draw_on=display_img)
                            if lane_overlay is not None:
                                display_img = lane_overlay
                        except Exception as e:
                            print(f"[ERROR] Lane detection failed: {e}")

                    if hasattr(env, "ACC_ACTIVE") and env.ACC_ACTIVE and getattr(env, "vehicle", None) is not None:
                        try:
                            v = env.vehicle.get_velocity()
                            kmh = int(3.6 * np.sqrt(v.x**2 + v.y**2 + v.z**2))
                            dist_text = (
                                f"Dist: {env.FILTERED_DISTANCE:.1f}m"
                                if np.isfinite(env.FILTERED_DISTANCE)
                                else "Dist: N/A"
                            )
                            acc_info = f"ACC {kmh}/{env.PREFERRED_SPEED}km/h {dist_text}"
                            cv2.rectangle(display_img, (4, 6), (260, 26), (0, 0, 0), -1)
                            cv2.putText(
                                display_img,
                                acc_info,
                                (8, 21),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (0, 255, 0),
                                1,
                                cv2.LINE_AA,
                            )
                        except Exception:
                            pass

                    if save_frames_dir and not saved_frames and step_count >= 15 and env.front_camera is not None:
                        out_dir = Path(save_frames_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_dir / "03_semantic_camera.png"), env.front_camera)
                        cv2.imwrite(str(out_dir / "04_acc_combined_view.png"), display_img)
                        print(f"[INFO] Saved verification frames to {out_dir}")
                        saved_frames = True

                    if render:
                        cv2.imshow(window_name, display_img)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                if done:
                    print(f"[INFO] Episode ended. Total reward: {total_reward:.2f}")
                    obs, _ = env.reset()
                    step_count = 0
                    total_reward = 0.0

                time.sleep(0.01)
            except KeyboardInterrupt:
                print("[INFO] Inference interrupted by user.")
                break
            except Exception as e:
                print(f"[ERROR] Step failed: {e}")
                traceback.print_exc()
                break
    except Exception as e:
        print(f"[CRITICAL ERROR] {e}")
        traceback.print_exc()
    finally:
        print(f"[INFO] Finished after {step_count} steps. Total reward: {total_reward:.2f}")
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    default_model = base_dir / "models" / "ppo_acc_500000.zip"
    default_yolo = base_dir / "models" / "yolov8n.pt"
    default_lane = base_dir / "models" / "culane_18.pth"

    parser = argparse.ArgumentParser(description="Run AI-Powered ACC inference in CARLA")
    parser.add_argument("--host", default="localhost", help="CARLA server host")
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port")
    parser.add_argument("--model", default=str(default_model), help="Path to saved PPO .zip model")
    parser.add_argument("--yolo", default=str(default_yolo), help="Path to YOLOv8 weights (.pt)")
    parser.add_argument("--lane-weights", default=str(default_lane), help="Path to optional UFLD culane_18.pth")
    parser.add_argument("--duration", type=int, default=600, help="Inference duration in seconds")
    parser.add_argument("--no-render", action="store_true", help="Disable OpenCV preview window")
    parser.add_argument("--save-frames", default=None, help="Directory to save sample screenshots")
    args = parser.parse_args()

    print(f"Using PPO model from: {args.model}")
    print(f"Using YOLO weights from: {args.yolo}")
    run_inference(
        model_path=args.model,
        yolo_weights_path=args.yolo,
        lane_weights_path=args.lane_weights,
        host=args.host,
        port=args.port,
        duration=args.duration,
        render=not args.no_render,
        save_frames_dir=args.save_frames,
    )
