# Muse wave control for the Hiwonder hand

The Raspberry Pi receives four EEG channels over Bluetooth LE, estimates five band powers, and maps them to the thumb through little finger. The dashboard provides wave and gesture control, timed recording, and session reports.

## Run on the Pi

Use the Pi's system Python with NumPy, BlueZ and the Python D-Bus bindings. Physical operation uses the Hiwonder board SDK, PyYAML, `fuser`, and the vendor installation at `/home/pi/uhandpi`. Run from the checkout so recorded playback can find the existing `session_4.csv` at the repository root.

```sh
cd muse_hand
export MUSE_ADDRESS='AA:BB:CC:DD:EE:FF'  # replace with your headset's Bluetooth address
/usr/bin/python3 camera_feed.py
```

Open `http://127.0.0.1:8000` on the Pi, or forward port 8000 over SSH to the PC. Choose **Live Muse continuous wave** and start the preview with the headband on and the performer resting. Finger movement is armed separately.

For physical Muse or recorded playback, place the hand's own verified `travel_limits.json` beside `hand_control.py`. On the original Pi this file is in the deployed project directory. Gesture calibration and timed recordings are also stored locally.

## Hardware-free checks

```sh
python3 -m unittest discover -s . -q
node test_camera_browser.js
node test_session_mapping.js
```
