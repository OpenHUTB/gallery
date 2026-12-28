#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MediaPipe hand-gesture control for an AirSim multirotor drone.

Based on the open-source implementation by chwee:
    https://github.com/chwee/AutonomusDroneHandGestureProject

Improvements over the original ``gesture_controller.py``:
    1. Single ``main.py`` entry point with self-contained model/label paths.
    2. Majority voting over recent frames to suppress single-frame misclassification.
    3. Takeoff to a safe hover altitude and turn away from the initial wall.
    4. Configurable altitude / radius / velocity safety limits with auto-hover.
    5. Bug fixes in ``airsim_controller.py`` (y-axis velocity, math.pi, clean release).
    6. Lost-hand timeout: hover automatically when no hand is seen for a while.
    7. Frame-rate independent velocity shaping (acceleration limit + low-pass).
    8. Gesture switch cooldown and rate-limited yaw command.
    9. Per-frame flight logger (CSV) for plotting speed / altitude curves.
    10. Hand input quality gate (handedness score + landmark bounds).

Usage:
    python main.py
"""

import argparse
import copy
import csv
import itertools
import os
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2 as cv
import mediapipe as mp
import numpy as np

# Resolve the AirSim Python client when it is shipped next to this module.
# The school build provides ``airsim/`` (5 pure-Python files) in its parent folder.
MODULE_DIR = Path(__file__).resolve().parent


def ensure_airsim_client():
    """Import ``airsim`` from site-packages or a local sibling client folder."""
    try:
        import airsim
        return airsim
    except ImportError:
        pass
    candidates = [
        os.environ.get("AIRSIM_CLIENT_PATH", ""),
        str(MODULE_DIR.parent / "airsim"),
        str(MODULE_DIR / "airsim"),
        str(MODULE_DIR.parent / "PythonClient"),
    ]
    for path in candidates:
        if path and (Path(path) / "airsim" / "client.py").is_file():
            sys.path.insert(0, path)
            import airsim
            print("Using local AirSim client:", path)
            return airsim
    raise ImportError(
        "Cannot find the 'airsim' Python client. Install it or place the "
        "AirSim PythonClient/airsim folder next to this module."
    )


airsim = ensure_airsim_client()
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from airsim_controller import SimpleTerminalController  # noqa: E402
from model import KeyPointClassifier, PointHistoryClassifier  # noqa: E402
from utils import CvFpsCalc  # noqa: E402

# Safety limits (AirSim uses an upward-negative Z axis, so z_val = -2 means 2 m AGL).
MAX_VELOCITY = 8.0
MAX_ALTITUDE = 8.0
MAX_RADIUS = 15.0
VOTE_WINDOW = 5
HISTORY_LENGTH = 16
LOST_HOVER_DELAY = 2.0
SWITCH_COOLDOWN = 0.3
MIN_HAND_SCORE = 0.8
EDGE_MARGIN = 0.03
DEFAULT_LOG_PATH = MODULE_DIR / "logs" / "flight_log.csv"


def get_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="AirSim drone control with MediaPipe hand gestures"
    )
    parser.add_argument("--device", type=int, default=0, help="webcam index")
    parser.add_argument("--width", type=int, default=960, help="capture width")
    parser.add_argument("--height", type=int, default=540, help="capture height")
    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)

    # Improvement parameters
    parser.add_argument(
        "--initial-yaw", type=float, default=180.0,
        help="yaw (degrees) to face after takeoff; 0 disables the turn"
    )
    parser.add_argument(
        "--hover-altitude", type=float, default=2.0,
        help="initial climb altitude in meters above ground"
    )
    parser.add_argument("--max-velocity", type=float, default=MAX_VELOCITY)
    parser.add_argument("--max-altitude", type=float, default=MAX_ALTITUDE)
    parser.add_argument("--max-radius", type=float, default=MAX_RADIUS)
    parser.add_argument("--vote-window", type=int, default=VOTE_WINDOW)
    parser.add_argument(
        "--lost-hover-delay", type=float, default=LOST_HOVER_DELAY,
        help="seconds without a hand before auto-hover; 0 disables it"
    )
    parser.add_argument(
        "--switch-cooldown", type=float, default=SWITCH_COOLDOWN,
        help="minimum seconds between two different gesture commands; 0 disables it"
    )
    parser.add_argument(
        "--log-path", type=str, default=str(DEFAULT_LOG_PATH),
        help="CSV path for per-frame flight log; empty string disables logging"
    )
    parser.add_argument(
        "--min-hand-score", type=float, default=MIN_HAND_SCORE,
        help="minimum handedness confidence to accept a hand; 0 disables it"
    )
    parser.add_argument(
        "--edge-margin", type=float, default=EDGE_MARGIN,
        help="landmarks outside [margin, 1-margin] mark the hand as clipped; 0 disables it"
    )
    return parser.parse_args()


def load_labels():
    """Load gesture class names from the bundled CSV label files."""
    keypoint_path = (
        MODULE_DIR / "model" / "keypoint_classifier"
        / "keypoint_classifier_label.csv"
    )
    history_path = (
        MODULE_DIR / "model" / "point_history_classifier"
        / "point_history_classifier_label.csv"
    )
    with open(keypoint_path, encoding="utf-8-sig") as f:
        keypoint_labels = [row[0] for row in csv.reader(f)]
    with open(history_path, encoding="utf-8-sig") as f:
        history_labels = [row[0] for row in csv.reader(f)]
    return keypoint_labels, history_labels


def majority_vote(history, window):
    """Return the most frequent gesture ID among the latest ``window`` frames."""
    if not history:
        return None
    return Counter(list(history)[-window:]).most_common(1)[0][0]


def check_safety_bounds(position, max_altitude, max_radius):
    """Return a warning string when the drone leaves the safe flight envelope."""
    altitude = -position.z_val
    if altitude > max_altitude:
        return "altitude limit (%.1f m)" % max_altitude
    radius = np.hypot(position.x_val, position.y_val)
    if radius > max_radius:
        return "radius limit (%.1f m)" % max_radius
    return ""


def check_hand_quality(hand_landmarks, handedness, min_score, edge_margin):
    """Return (is_valid, score, reason) for the detected hand.

    A hand is rejected when the handedness confidence is too low or any of
    the 21 landmarks lies too close to the image border (clipped hand), since
    the TFLite classifier was trained on complete, centered right hands.
    """
    score = handedness.classification[0].score
    if min_score > 0 and score < min_score:
        return False, score, "LOW_SCORE"
    if edge_margin > 0:
        for landmark in hand_landmarks.landmark:
            if not (edge_margin <= landmark.x <= 1.0 - edge_margin
                    and edge_margin <= landmark.y <= 1.0 - edge_margin):
                return False, score, "CLIPPED"
    return True, score, ""


def calc_bounding_rect(image, landmarks):
    """Compute the bounding rectangle of the 21 hand landmarks."""
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_array = np.empty((0, 2), int)
    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_array = np.append(
            landmark_array, np.array((landmark_x, landmark_y))[None, :], axis=0
        )
    x, y, w, h = cv.boundingRect(landmark_array)
    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    """Convert normalized MediaPipe landmarks to pixel coordinates."""
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point


def pre_process_landmark(landmark_list):
    """Convert landmarks to relative coordinates and normalize to [-1, 1]."""
    temp = copy.deepcopy(landmark_list)
    base_x, base_y = temp[0]
    for index, point in enumerate(temp):
        temp[index][0] = point[0] - base_x
        temp[index][1] = point[1] - base_y
    flat = list(itertools.chain.from_iterable(temp))
    max_value = max(list(map(abs, flat))) or 1
    return [n / max_value for n in flat]


def pre_process_point_history(image, point_history):
    """Convert fingertip trajectory to relative, image-normalized coordinates."""
    image_width, image_height = image.shape[1], image.shape[0]
    temp = copy.deepcopy(point_history)
    base_x, base_y = temp[0]
    for index, point in enumerate(temp):
        temp[index][0] = (point[0] - base_x) / image_width
        temp[index][1] = (point[1] - base_y) / image_height
    return list(itertools.chain.from_iterable(temp))


def draw_landmarks(image, landmark_point):
    """Draw the 21-point hand skeleton and keypoints."""
    if len(landmark_point) > 0:
        finger_edges = [
            (2, 3), (3, 4),                 # thumb
            (5, 6), (6, 7), (7, 8),         # index
            (9, 10), (10, 11), (11, 12),    # middle
            (13, 14), (14, 15), (15, 16),   # ring
            (17, 18), (18, 19), (19, 20),   # little
            (0, 1), (1, 2), (2, 5), (5, 9),
            (9, 13), (13, 17), (17, 0),     # palm
        ]
        for start, end in finger_edges:
            cv.line(image, tuple(landmark_point[start]),
                    tuple(landmark_point[end]), (0, 0, 0), 6)
            cv.line(image, tuple(landmark_point[start]),
                    tuple(landmark_point[end]), (255, 255, 255), 2)
        for index, landmark in enumerate(landmark_point):
            radius = 8 if index in (4, 8, 12, 16, 20) else 5
            cv.circle(image, (landmark[0], landmark[1]), radius,
                      (255, 255, 255), -1)
            cv.circle(image, (landmark[0], landmark[1]), radius,
                      (0, 0, 0), 1)
    return image


def draw_bounding_rect(use_brect, image, brect):
    """Draw the outer bounding box around the hand."""
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)
    return image


def draw_overlay_text(image, text, y, scale=1.0, color=(255, 255, 255)):
    """Draw high-contrast text with a black outline."""
    cv.putText(image, text, (10, y), cv.FONT_HERSHEY_SIMPLEX,
               scale, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, text, (10, y), cv.FONT_HERSHEY_SIMPLEX,
               scale, color, 2, cv.LINE_AA)


def draw_info_text(image, brect, handedness, hand_sign_text):
    """Draw the handedness label near the hand and the gesture name on top."""
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)
    info_text = handedness.classification[0].label[0:] + " hand"
    if hand_sign_text:
        info_text += ":" + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
    if hand_sign_text:
        draw_overlay_text(image, "Hand Gesture:" + hand_sign_text, 60)
    return image


def draw_point_history(image, point_history):
    """Draw the fingertip trail used for clockwise/anticlockwise recognition."""
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)
    return image


def initialize_flight(controller, args):
    """Take off, climb to a safe hover altitude, and face an open direction.

    Uses the same velocity-Z API as the gesture controller instead of the
    position controller, which is unreliable on the school AirSim build.
    """
    controller.run("takeoff")
    time.sleep(0.3)  # let the flight controller settle after takeoff
    if args.hover_altitude > 0:
        target_z = -args.hover_altitude
        for _ in range(8):
            cur_z = controller.client.getMultirotorState().kinematics_estimated.position.z_val
            if abs(cur_z - target_z) < 0.4:
                break
            controller.client.moveByVelocityZAsync(
                0, 0, target_z, 0.4,
                airsim.DrivetrainType.MaxDegreeOfFreedom,
                airsim.YawMode(True, 0),
            ).join()
            time.sleep(0.1)
        cur_z = controller.client.getMultirotorState().kinematics_estimated.position.z_val
        print("Climbed to safe altitude: %.2f m (target %.1f m)"
              % (-cur_z, args.hover_altitude))
    if args.initial_yaw:
        cur_z = controller.client.getMultirotorState().kinematics_estimated.position.z_val
        controller.client.moveByVelocityZAsync(
            0, 0, cur_z, 0.5,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(False, args.initial_yaw),
        ).join()
        print("Turned to initial yaw: %.1f deg" % args.initial_yaw)


def main():
    args = get_args()
    keypoint_labels, history_labels = load_labels()

    # Camera preparation
    print("Opening camera %d ..." % args.device, flush=True)
    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam %d. Check Windows camera permission."
                           % args.device)
    print("Camera ready (%dx%d)" % (args.width, args.height), flush=True)

    # TFLite model preparation
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    keypoint_classifier = KeyPointClassifier()
    point_history_classifier = PointHistoryClassifier()

    # AirSim controller + safe takeoff
    controller = SimpleTerminalController(maxmin_velocity=args.max_velocity)
    initialize_flight(controller, args)

    # Buffers for temporal filtering
    cvFpsCalc = CvFpsCalc(buffer_len=10)
    point_history = deque(maxlen=HISTORY_LENGTH)
    finger_gesture_history = deque(maxlen=HISTORY_LENGTH)
    sign_history = deque(maxlen=max(args.vote_window, 1))
    safety_hits = 0
    lost_hovers = 0
    switch_count = 0
    low_quality_frames = 0
    last_seen_time = time.time()
    lost_hover_active = False
    last_frame_time = time.monotonic()
    start_time = time.time()

    # Improvement: debounce gesture switches so a single misclassification
    # cannot immediately change the active command.
    active_instruction = "Stop"
    last_switch_time = 0.0

    # Improvement: per-frame flight log for quantitative evaluation.
    log_file = None
    log_writer = None
    if args.log_path:
        log_path = Path(args.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log_writer = csv.DictWriter(log_file, fieldnames=[
            "t", "state", "gesture", "cmd_vx", "cmd_vy", "cmd_vz", "cmd_yaw",
            "real_vx", "real_vy", "real_vz", "altitude", "fps", "hand_score",
        ])
        log_writer.writeheader()
        print("Flight log:", log_path, flush=True)

    print("Gesture control running. Press ESC to land and exit.")
    while True:
        now = time.monotonic()
        dt = min(max(now - last_frame_time, 0.01), 0.2)
        last_frame_time = now

        quad_vel = controller.client.getMultirotorState().kinematics_estimated.linear_velocity
        fps = cvFpsCalc.get()

        if cv.waitKey(10) == 27:  # ESC
            break

        ret, image = cap.read()
        if not ret:
            break
        image = cv.flip(image, 1)  # mirror display
        debug_image = copy.deepcopy(image)

        # Hand landmark inference
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        warning = ""
        hand_detected = results.multi_hand_landmarks is not None
        hand_score = 0.0
        quality_reason = ""
        if hand_detected:
            quality_ok, hand_score, quality_reason = check_hand_quality(
                results.multi_hand_landmarks[0],
                results.multi_handedness[0],
                args.min_hand_score,
                args.edge_margin,
            )
        else:
            quality_ok = False

        if quality_ok:
            last_seen_time = time.time()
            if lost_hover_active:
                lost_hover_active = False
                active_instruction = "Stop"
                last_switch_time = 0.0
                print("Gesture recovered, resuming control.")
            for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness):
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                processed_landmarks = pre_process_landmark(landmark_list)
                processed_history = pre_process_point_history(
                    debug_image, point_history)

                hand_sign_id = keypoint_classifier(processed_landmarks)
                # Real-time fingertip trail uses the raw gesture ID.
                if hand_sign_id == 7:
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                finger_gesture_id = 0
                if len(processed_history) == HISTORY_LENGTH * 2:
                    finger_gesture_id = point_history_classifier(
                        processed_history)
                finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(
                    finger_gesture_history).most_common(1)[0][0]

                # Improvement: majority vote suppresses single-frame jitter.
                sign_history.append(hand_sign_id)
                stable_sign_id = majority_vote(sign_history, args.vote_window)

                debug_image = draw_bounding_rect(True, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image, brect, handedness,
                    keypoint_labels[hand_sign_id])

                if stable_sign_id == 7:
                    finger_history_text = history_labels[most_common_fg_id]
                    draw_overlay_text(
                        debug_image,
                        "Finger history: " + finger_history_text, 90)
                    instruction = finger_history_text
                else:
                    instruction = keypoint_labels[stable_sign_id]

                # Improvement: enforce a safe flight envelope (bypasses cooldown).
                position = controller.client.getMultirotorState().kinematics_estimated.position
                warning = check_safety_bounds(
                    position, args.max_altitude, args.max_radius)
                if warning:
                    instruction = "Stop"
                    safety_hits += 1
                    active_instruction = "Stop"
                    last_switch_time = time.time()
                    state = "SAFETY_STOP"
                else:
                    # Improvement: a new gesture must persist past the cooldown.
                    now_t = time.time()
                    if (instruction != active_instruction
                            and (args.switch_cooldown <= 0
                                 or now_t - last_switch_time >= args.switch_cooldown)):
                        active_instruction = instruction
                        last_switch_time = now_t
                        switch_count += 1
                    state = "CONTROL"

                controller.handle_gesture(active_instruction, quad_vel, dt)
        else:
            # Rejected hand (low confidence / clipped) is treated like no hand:
            # it never refreshes last_seen_time and never enters the vote.
            if hand_detected:
                low_quality_frames += 1
            point_history.append([0, 0])
            sign_history.clear()
            lost_seconds = time.time() - last_seen_time
            if args.lost_hover_delay > 0 and lost_seconds >= args.lost_hover_delay:
                if not lost_hover_active:
                    controller.client.cancelLastTask()
                    controller.client.hoverAsync().join()
                    lost_hover_active = True
                    lost_hovers += 1
                    print("No valid hand for %.1f s: hovering." % lost_seconds)
                active_instruction = "Stop"
                state = "LOST_HOVER"
                if hand_detected:
                    draw_overlay_text(
                        debug_image,
                        "LOW CONFIDENCE (%s, %.2f): HOVERING"
                        % (quality_reason, hand_score),
                        60, color=(0, 0, 255))
                else:
                    draw_overlay_text(
                        debug_image, "LOST: HOVERING (%.1fs)" % lost_seconds,
                        60, color=(0, 0, 255))
            else:
                controller.smooth_decay(quad_vel, dt)
                active_instruction = "Stop"
                state = "LOW_CONFIDENCE" if hand_detected else "DECAY"
                if hand_detected:
                    draw_overlay_text(
                        debug_image,
                        "LOW CONFIDENCE (%s, %.2f)" % (quality_reason, hand_score),
                        60, color=(0, 165, 255))
                else:
                    draw_overlay_text(
                        debug_image, "No gesture detected (%.1fs)" % lost_seconds, 60)

        debug_image = draw_point_history(debug_image, point_history)
        draw_overlay_text(debug_image, "FPS:" + str(fps), 30)
        if warning:
            draw_overlay_text(
                debug_image, "SAFETY LIMIT: " + warning, 120,
                scale=0.8, color=(0, 0, 255))

        if log_writer is not None:
            pos = controller.client.getMultirotorState().kinematics_estimated.position
            log_writer.writerow({
                "t": round(time.time() - start_time, 3),
                "state": state,
                "gesture": active_instruction,
                "cmd_vx": round(controller.vx, 3),
                "cmd_vy": round(controller.vy, 3),
                "cmd_vz": round(controller.vz, 3),
                "cmd_yaw": round(controller.yaw, 2),
                "real_vx": round(quad_vel.x_val, 3),
                "real_vy": round(quad_vel.y_val, 3),
                "real_vz": round(quad_vel.z_val, 3),
                "altitude": round(-pos.z_val, 3),
                "fps": round(fps, 1),
                "hand_score": round(hand_score, 3),
            })

        cv.imshow("Hand Gesture Recognition", debug_image)

    # Clean shutdown: hover, release API control, close windows
    controller.release()
    cap.release()
    hands.close()
    cv.destroyAllWindows()
    if log_file is not None:
        log_file.close()
    final = controller.client.getMultirotorState().kinematics_estimated.position
    print("Session finished in %.1f s, safety interventions: %d, "
          "lost-hand hovers: %d, gesture switches: %d, low-quality frames: %d"
          % (time.time() - start_time, safety_hits, lost_hovers,
             switch_count, low_quality_frames))
    print("Final position: x=%.2f, y=%.2f, z=%.2f"
          % (final.x_val, final.y_val, final.z_val))


if __name__ == "__main__":
    main()
