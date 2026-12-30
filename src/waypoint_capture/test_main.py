import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, call, patch

import airsim
import cv2
import numpy as np

from main import fly, load_plan


class PlanTests(unittest.TestCase):
    def read(self, points, speed=2, override=None):
        path = Mock()
        path.read_text.return_value = json.dumps({"speed_mps": speed, "waypoints": points})
        return load_plan(path, override)

    def test_coordinates_and_override(self):
        self.assertEqual(self.read([[0, 0, 5], [-1, 3, 2.5]], override=1.5),
                         (1.5, [(0, 0, -5), (-1, 3, -2.5)]))

    def test_default_plan(self):
        speed, route = load_plan(Path(__file__).with_name("route.json"))
        self.assertEqual(speed, 2)
        self.assertEqual(len(route), 5)
        self.assertEqual(route[0], route[-1])

    def test_invalid_speed(self):
        for value in (0, -1, True, "2", float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.read([[1, 1, 1]], speed=value)

    def test_invalid_waypoints(self):
        for points in ([], [[0, 1]], [[0, 0, -2]], [[0, 0, 0]], [[0, "1", 5]],
                       [[0, True, 5]], [[0, float("nan"), 5]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                self.read(points)


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=airsim.MultirotorClient)
        self.client.isRecording.return_value = False
        self.state = self.client.getMultirotorState.return_value
        self.state.landed_state = airsim.LandedState.Landed
        self.state.kinematics_estimated.position = airsim.Vector3r()
        self.client.takeoffAsync.return_value.get.side_effect = self.lift
        self.client.landAsync.return_value.get.side_effect = self.touch_down
        self.client.moveToPositionAsync.side_effect = self.move
        self.route = [(0, 0, -5), (4, 0, -5)]

    def move(self, x, y, z, speed, timeout_sec):
        self.state.kinematics_estimated.position = airsim.Vector3r(x, y, z)
        return self.client.moveToPositionAsync.return_value

    def lift(self):
        self.state.landed_state = airsim.LandedState.Flying
        self.state.kinematics_estimated.position.z_val = -1.6
        return False

    def touch_down(self):
        self.state.landed_state = airsim.LandedState.Landed
        self.state.kinematics_estimated.position = airsim.Vector3r()
        self.state.kinematics_estimated.linear_velocity = airsim.Vector3r()
        return True

    def test_waypoint_photos(self):
        self.state.kinematics_estimated.linear_velocity = airsim.Vector3r()
        image = np.full((8, 12, 3), 128, dtype=np.uint8)
        png = cv2.imencode(".png", image)[1].tobytes()
        self.client.simGetImage.side_effect = [None, png, png]
        with TemporaryDirectory() as folder, patch("main.time.sleep"):
            fly(self.client, 2, self.route, output=folder)
            files = sorted(Path(folder).glob("*/*.png"))
            self.assertEqual([p.name for p in files], ["waypoint_001.png", "waypoint_002.png"])
            self.assertTrue(all(p.read_bytes() == png for p in files))
            self.assertEqual(self.client.simGetImage.call_count, 3)

    def test_camera_failure_lands(self):
        self.state.kinematics_estimated.linear_velocity = airsim.Vector3r()
        self.client.simGetImage.return_value = b"bad"
        with TemporaryDirectory() as folder, patch("main.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "未获取到有效图像"):
                fly(self.client, 2, self.route, output=folder)
            self.assertFalse(list(Path(folder).rglob("*.png")))
        self.client.landAsync.assert_called_once()
        self.client.enableApiControl.assert_called_with(False)

    def test_moving_drone_cannot_take_photo(self):
        self.state.kinematics_estimated.linear_velocity = airsim.Vector3r(1, 0, 0)
        with TemporaryDirectory() as folder, self.assertRaisesRegex(RuntimeError, "悬停超时"):
            fly(self.client, 2, self.route, output=folder)
        self.client.simGetImage.assert_not_called()

    def test_flight_and_release(self):
        fly(self.client, 1.5, self.route, record=True)
        moves = self.client.moveToPositionAsync.call_args_list
        self.assertEqual([c.args for c in moves], [(0, 0, -5, 1.5), (4, 0, -5, 1.5)])
        self.client.startRecording.assert_called_once()
        self.client.stopRecording.assert_called_once()
        self.client.landAsync.assert_called_once()
        self.assertEqual(self.client.armDisarm.call_args_list, [call(True), call(False)])
        self.assertEqual(self.client.enableApiControl.call_args_list, [call(True), call(False)])

    def test_missed_waypoint_stops_route(self):
        self.client.moveToPositionAsync.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "航点 1 未到达"):
            fly(self.client, 2, self.route)
        self.client.moveToPositionAsync.assert_called_once()
        self.client.landAsync.assert_called_once()

    def test_correct_short_overshoot(self):
        def overshoot(x, y, z, speed, timeout_sec):
            return self.move(x + 0.6, y, z, speed, timeout_sec)

        def apply_velocity(vx, vy, vz, duration):
            self.state.kinematics_estimated.position.x_val += vx * duration
            return self.client.moveByVelocityAsync.return_value

        self.client.moveToPositionAsync.side_effect = overshoot
        self.client.moveByVelocityAsync.side_effect = apply_velocity
        fly(self.client, 2, self.route[:1])
        calls = self.client.moveByVelocityAsync.call_args_list
        self.assertAlmostEqual(calls[0].args[0], -0.6)
        self.assertEqual(calls[-1].args[:3], (0, 0, 0))

    def test_do_not_disarm_while_airborne(self):
        self.client.landAsync.return_value.get.side_effect = None
        self.client.landAsync.return_value.get.return_value = False
        with self.assertRaisesRegex(RuntimeError, "未确认降落"):
            fly(self.client, 2, self.route)
        self.client.armDisarm.assert_called_once_with(True)
        self.client.enableApiControl.assert_called_with(False)

    def test_interrupted_route(self):
        self.client.moveToPositionAsync.return_value.get.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            fly(self.client, 2, self.route, record=True)
        self.client.stopRecording.assert_called_once()
        self.client.landAsync.assert_called_once()
        self.client.enableApiControl.assert_called_with(False)

    def test_no_takeover_in_flight(self):
        self.lift()
        with self.assertRaises(RuntimeError):
            fly(self.client, 2, self.route)
        self.client.enableApiControl.assert_not_called()

    def test_no_lift(self):
        self.client.takeoffAsync.return_value.get.side_effect = None
        with self.assertRaises(RuntimeError):
            fly(self.client, 2, self.route)
        self.client.moveToPositionAsync.assert_not_called()
        self.client.enableApiControl.assert_called_with(False)


if __name__ == "__main__":
    unittest.main()
