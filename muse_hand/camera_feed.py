#!/usr/bin/env python3
"""Serve the Muse session dashboard and run its hand-control loop.

Run with Python 3; forward port 8000 in VS Code when connected over SSH.
Camera capture is used only for an explicit tracking request or camera diagnostic.
"""

import argparse
import hmac
import json
from pathlib import Path
import re
import secrets
import shutil
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from hand_control import HandControl, HandTracker
from muse_recording import report_history, waveform_detail, waveform_envelope
from performance_report import performance_report
from eeg_demo import DATASET, csv_data
from session_playback import DATASET as SESSION_DATASET
from travel_limits import status as travel_status

PAGE = Path(__file__).with_name("camera_app.html").read_bytes()


def make_handler(control=None, token=None):
    control = control if control is not None else HandControl()
    token = token or secrets.token_urlsafe(32)
    page = PAGE.replace(b"__CONTROL_TOKEN__", token.encode("ascii"))

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            encoded = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self):
            try:
                self.connection.settimeout(3)
                if self.path != "/api/control":
                    self.send_error(404)
                    return
                supplied = self.headers.get("X-Control-Token", "")
                if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("ascii")):
                    self.send_json(403, {"error": "Reload the page to authorize controls."})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2048:
                    raise ValueError("Invalid request size")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected JSON request")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                client = data.get("client")
                if not isinstance(client, str) or not 1 <= len(client) <= 64:
                    raise ValueError("Invalid browser client")
                state = control.command(
                    data.get("action"), client, data.get("orientation", "rotate"),
                    confirmed=data.get("confirmed") is True,
                    stop_reason=data.get("stop_reason", "user"),
                    finger=data.get("finger"), curl=data.get("curl"),
                    revision=data.get("revision"), speed=data.get("speed"),
                    duration=data.get("duration"),
                    turn_control=data.get("turn_control") is True, pulse_control=data.get("pulse_control") is True,
                )
                self.send_json(200, state)
            except (ValueError, UnicodeError) as error:
                self.send_json(400, {"error": str(error)})
            except (OSError, TimeoutError):
                return

        def do_GET(self):
            if self.path == "/api/muse-recordings":
                self.send_json(200, report_history(control.recording_root))
                return
            recording = re.fullmatch(r"/api/muse-recordings/(\d{8}T\d{6}Z-[0-9a-f]{12})/(samples\.csv|sensors\.csv|sensor-timeline\.json|report\.json|performance|waveform|detail/\d{1,4})", self.path)
            if recording:
                identifier, name = recording.groups()
                directory = control.recording_root / identifier
                if not (directory / "report.json").is_file():
                    self.send_error(404)
                    return
                path = directory / name
                try:
                    if name == "performance":
                        self.send_json(200, performance_report(directory))
                        return
                    if name.startswith("detail/"):
                        start = int(name.split("/")[1])
                        self.send_json(200, waveform_detail(directory / "samples.csv", start))
                        return
                    if name == "waveform":
                        info = json.loads((directory / "report.json").read_text())
                        csv_path = directory / "samples.csv"
                        self.send_json(200, waveform_envelope(csv_path, info["elapsed"], csv_path.stat().st_mtime_ns))
                        return
                    with path.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv" if name.endswith("csv") else "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(path.stat().st_size))
                        self.send_header("Content-Disposition", f'attachment; filename="muse-{identifier}-{name}"')
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except FileNotFoundError:
                    self.send_error(404)
                return
            if self.path not in ("/", "/api/status", "/api/eeg-demo",
                                 "/eeg_demo.js", "/sample_muse_demo.csv",
                                 "/api/session-playback", "/session_playback.js", "/session_mapping.js", "/muse_report.js", "/muse_sensors.js"):
                self.send_error(404)
                return
            try:
                if self.path == "/api/session-playback":
                    self.send_json(200, {**SESSION_DATASET, "physical_limits": travel_status()})
                    return
                if self.path in ("/session_playback.js", "/session_mapping.js", "/muse_report.js", "/muse_sensors.js"):
                    payload = Path(__file__).with_name(self.path[1:]).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/javascript; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/api/eeg-demo":
                    self.send_json(200, DATASET)
                    return
                if self.path in ("/eeg_demo.js", "/sample_muse_demo.csv"):
                    is_csv = self.path.endswith(".csv")
                    payload = csv_data() if is_csv else Path(__file__).with_name("eeg_demo.js").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8" if is_csv else "text/javascript; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    if is_csv:
                        self.send_header("Content-Disposition", 'attachment; filename="sample_muse_demo.csv"')
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/api/status":
                    self.send_json(200, control.status())
                    return
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(page)
            except (OSError, TimeoutError):
                # Browser closed, refreshed, or stopped consuming the stream.
                return

        def log_message(self, format, *args):
            # Heartbeats are frequent; keep the terminal useful for camera errors.
            if self.path not in ("/api/control", "/api/status"):
                super().log_message(format, *args)

    return Handler


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/video0", help="USB camera device")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: local only)")
    parser.add_argument("--port", type=positive_int, default=8000)
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=480)
    parser.add_argument("--fps", type=positive_int, default=20)
    parser.add_argument("--hand-model", choices=("lite", "full"), default="lite",
                        help="MediaPipe landmark model (full may be more accurate but slower)")
    parser.add_argument("--flip", action="store_true", help="Flip vertically, like Hiwonder's preview")
    parser.add_argument("--check", action="store_true", help="Capture one frame and exit")
    args = parser.parse_args()
    if args.port > 65535:
        parser.error("--port must be at most 65535")

    camera = None
    def open_camera():
        import cv2
        capture = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open {args.device}.")
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    complexity = 0 if args.hand_model == "lite" else 1
    control = HandControl(tracker_factory=lambda: HandTracker(model_complexity=complexity))
    watchdog_stop = threading.Event()

    def watch():
        while not watchdog_stop.wait(0.1):
            control.watchdog()

    watchdog_thread = threading.Thread(target=watch, daemon=True)
    watchdog_thread.start()

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    server = None
    server_thread = None
    try:
        if args.check:
            camera = open_camera()
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Camera did not return a frame.")
            print(f"Camera OK: {args.device}, {frame.shape[1]}x{frame.shape[0]}", flush=True)
            return 0
        server = ThreadingHTTPServer((args.host, args.port), make_handler(control))
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        print(f"Dashboard ready: http://{args.host}:{args.port}", flush=True)
        while True:
            started = time.monotonic()
            with control.lock:
                tracking = control.mode in ("track", "copy")
                generation = control.generation
                if not tracking:
                    control.process(None)
            if tracking:
                try:
                    if camera is None:
                        camera = open_camera()
                    ok, frame = camera.read()
                    if not ok or frame is None:
                        raise RuntimeError("No camera frame for tracking.")
                    if args.flip:
                        frame = frame[::-1]
                    control.process(frame)
                except (ImportError, RuntimeError, OSError) as exc:
                    with control.lock:
                        if generation == control.generation:
                            control.stop(f"Tracking stopped. {exc}")
            elif camera is not None:
                camera.release()
                camera = None
            time.sleep(max(0, 1 / args.fps - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
        return 0
    except (OSError, RuntimeError, ImportError) as error:
        print(f"Dashboard error: {error}", file=sys.stderr)
        return 1
    finally:
        control.stop()
        watchdog_stop.set()
        watchdog_thread.join()
        if server is not None:
            if server_thread is not None:
                server.shutdown()
                server_thread.join()
            server.server_close()
        if camera is not None:
            camera.release()
        control.close()


if __name__ == "__main__":
    sys.exit(main())
