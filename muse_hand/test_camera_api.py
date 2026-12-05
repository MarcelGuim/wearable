"""HTTP integration tests, using fake frames and never initializing hardware."""

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import camera_feed
from hand_control import HandControl


class CameraAPITests(unittest.TestCase):
    def setUp(self):
        def forbidden():
            raise AssertionError("These HTTP tests must not initialize hardware or inference")

        self.control = HandControl(tracker_factory=forbidden, output_factory=forbidden)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), camera_feed.make_handler(self.control, "test-token")
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.control.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def post(self, payload, token="test-token"):
        request = Request(self.base + "/api/control", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "X-Control-Token": token})
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def test_page_contains_features_and_injected_token(self):
        with urlopen(self.base, timeout=3) as response:
            page = response.read().decode()
            self.assertIn('value="manual">Finger control</option>', page)
            self.assertIn('value="session">Recorded CSV session</option>', page)
            self.assertIn('value="bands" selected>Live Muse continuous wave</option>', page)
            self.assertIn('value="gestures">Muse gesture control</option>', page)
            self.assertIn("test-token", page)
            self.assertNotIn("__CONTROL_TOKEN__", page)
            self.assertNotIn('/stream.mjpg', page)
            self.assertIn('band-overview', page)
            self.assertEqual(response.headers["X-Frame-Options"], "DENY")

    def test_initial_status_is_read_only(self):
        with urlopen(self.base + "/api/status", timeout=3) as response:
            state = json.load(response)
        self.assertEqual(state["mode"], "preview")
        self.assertFalse(state["hardware_connected"])

    def test_recorded_dataset_and_preview_never_open_hardware(self):
        with urlopen(self.base + "/api/session-playback", timeout=3) as response:
            data = json.load(response)
        self.assertEqual(len(data["rows"]), 593)
        self.assertAlmostEqual(data["duration_seconds"], 59.311)
        code, state = self.post({"action": "session_preview", "client": "tab", "revision": 0})
        self.assertEqual(code, 200)
        self.assertEqual(state["mode"], "session")
        self.assertFalse(state["session_physical"])
        self.control.process(None)
        self.assertIsNone(self.control.output)
        self.assertIsNone(self.control.tracker)

    def test_recorded_run_requires_boolean_clearance(self):
        for confirmed in (False, "true", 1):
            code, state = self.post({"action": "session_run", "client": "tab", "confirmed": confirmed, "revision": 0})
            self.assertEqual(code, 400)
            self.assertEqual(self.control.mode, "preview")
            self.assertIsNone(self.control.output)

    def test_recorded_script_route_and_arbitrary_file_blocked(self):
        with urlopen(self.base + "/session_playback.js", timeout=3) as response:
            self.assertIn("javascript", response.headers["Content-Type"])
            self.assertTrue(response.read())
        with self.assertRaises(HTTPError) as failure:
            urlopen(self.base + "/session_4.csv", timeout=3)
        self.assertEqual(failure.exception.code, 404)

    def test_speed_api_is_validated_and_does_not_open_hardware(self):
        code, state = self.post({"action": "speed", "client": "tab", "speed": 0.5, "revision": 0})
        self.assertEqual(code, 200)
        self.assertEqual(state["speed"], 0.5)
        self.assertIsNone(self.control.output)
        code, _ = self.post({"action": "speed", "client": "tab", "speed": 9, "revision": state["revision"]})
        self.assertEqual(code, 400)
        code, state = self.post({"action": "manual", "client": "tab", "confirmed": True})
        code, error = self.post({"action": "speed", "client": "tab", "speed": 2, "revision": state["revision"]})
        self.assertEqual(code, 400)
        self.assertIn("Stop movement", error["error"])

    def test_missing_or_wrong_token_cannot_start(self):
        for token in ("", "wrong-token"):
            code, _ = self.post({"action": "track", "client": "tab"}, token)
            self.assertEqual(code, 403)
            self.assertEqual(self.control.mode, "preview")

    def test_preview_tracking_heartbeat_and_stop(self):
        code, state = self.post({"action": "track", "client": "tab", "orientation": "normal"})
        self.assertEqual(code, 200)
        self.assertEqual(state["mode"], "track")
        self.assertIsNone(self.control.tracker)
        self.assertEqual(self.control.orientation, "normal")
        code, state = self.post({"action": "heartbeat", "client": "tab"})
        self.assertEqual(code, 200)
        code, state = self.post({"action": "stop", "client": "other-tab"})
        self.assertEqual(code, 200)
        self.assertEqual(state["mode"], "preview")

    def test_copy_cannot_bypass_preview(self):
        code, data = self.post({"action": "copy", "client": "tab", "confirmed": True})
        self.assertEqual(code, 400)
        self.assertIn("Preview tracking first", data["error"])
        self.assertIsNone(self.control.output)

    def test_manual_api_passes_targets_and_revision_without_opening_hardware(self):
        code, data = self.post({"action": "manual", "client": "tab", "confirmed": "true"})
        self.assertEqual(code, 400)
        self.assertIn("Confirm", data["error"])
        code, state = self.post({"action": "manual", "client": "tab", "confirmed": True})
        self.assertEqual(code, 200)
        self.assertEqual(state["mode"], "manual")
        for finger in range(5):
            code, state = self.post({"action": "finger", "client": "tab", "confirmed": True,
                                     "finger": finger, "curl": finger / 4,
                                     "revision": state["revision"]})
            self.assertEqual(code, 200)
            self.assertEqual(state["manual_curls"][finger], finger / 4)
        self.assertEqual(state["manual_curls"], [0, 0.25, 0.5, 0.75, 1])
        code, state = self.post({"action": "finger", "client": "tab", "confirmed": True,
                                 "finger": "all", "curl": 1, "revision": state["revision"]})
        self.assertEqual(code, 200)
        self.assertEqual(state["manual_curls"], [1] * 5)
        self.assertIsNone(self.control.output)
        code, data = self.post({"action": "finger", "client": "tab", "confirmed": True,
                                "finger": 1, "curl": 0.5, "revision": 0})
        self.assertEqual(code, 400)
        self.assertIn("session changed", data["error"])

    def test_manual_api_rejects_invalid_targets(self):
        _, state = self.post({"action": "manual", "client": "tab", "confirmed": True})
        for changes in ({"finger": 5}, {"finger": True}, {"curl": "50"},
                        {"curl": float("nan")}, {"curl": 1.01}, {"confirmed": "true"}):
            with self.subTest(changes=changes):
                code, _ = self.post({"action": "finger", "client": "tab", "confirmed": True,
                                    "finger": 0, "curl": 0.5, "revision": state["revision"],
                                    **changes})
                self.assertEqual(code, 400)
                self.assertEqual(self.control.status()["manual_curls"], [None] * 5)

    def test_confirmation_must_be_boolean(self):
        code, data = self.post({"action": "copy", "client": "tab", "confirmed": "true"})
        self.assertEqual(code, 400)
        self.assertIn("Confirm", data["error"])

    def test_malformed_payloads_fail_without_state_change(self):
        for data in ([], None, {}, {"client": 8}, {"client": "tab", "action": "invalid"}):
            with self.subTest(data=data):
                code, _ = self.post(data)
                self.assertEqual(code, 400)
                self.assertEqual(self.control.mode, "preview")

    def test_other_tab_cannot_take_over(self):
        self.post({"action": "track", "client": "one"})
        code, data = self.post({"action": "track", "client": "two"})
        self.assertEqual(code, 400)
        self.assertIn("Another browser", data["error"])

    def test_camera_feed_removed(self):
        with self.assertRaises(HTTPError) as failure:
            urlopen(self.base + "/stream.mjpg", timeout=3)
        self.assertEqual(failure.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
