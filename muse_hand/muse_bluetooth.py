"""Stream synchronized classic Muse EEG over the Pi's BlueZ connection."""

import os
import select
import signal
import socket
import struct
import sys
import time
from contextlib import ExitStack, suppress


ADDRESS = os.environ.get("MUSE_ADDRESS", "").strip().upper()
DEVICE_NAME = "Muse headset"
UUID = "273e{:04x}-4c4d-454d-96be-f03bac821358"
# Outside the native signed 12-bit range. Only the camera app requests markers.
GAP_ROW = struct.pack("<4h", *([-32768] * 4))
AUX_TAG = struct.pack("<h", -32767)
AUX_FRAME = struct.Struct("<hH4xd20s4x")
SENSOR_IDS = (9, 10, 15, 16, 17)


class PacketGroup:
    """Join the four electrode packets by their unsigned 16-bit sample index."""

    def __init__(self):
        self.pending = {}
        self.last = None
        self.gap = False

    def add(self, channel, packet):
        if len(packet) != 20:
            raise ValueError("Unexpected EEG packet length.")
        seq = int.from_bytes(packet[:2], "big")
        if self.last is not None:
            forward = (seq - self.last) % 65536
            if forward not in range(1, 32768):
                return
        channels = self.pending.setdefault(seq, {})
        values = []
        for i in range(2, len(packet), 3):
            a, b, c = packet[i:i + 3]
            values.extend(((a << 4 | b >> 4) - 2048, ((b & 15) << 8 | c) - 2048))
        channels[channel] = values
        if len(self.pending) > 8:
            raise ValueError("Muse electrodes stopped delivering synchronized packets.")
        if len(channels) != 4:
            return
        # Commit only complete groups. Notifications for different channels
        # can interleave. A late group must never rewind the stream.
        self.gap = self.last is not None and (seq - self.last) % 65536 != 1
        self.last = seq
        self.pending = {n: parts for n, parts in self.pending.items()
                        if 0 < (n - seq) % 65536 < 32768}
        return b"".join(struct.pack("<4h", *row) for row in zip(*(channels[i] for i in range(4))))


def has_active_channels(tree, device_path):
    for path, interfaces in tree.items():
        if str(path).startswith(device_path + "/"):
            props = interfaces.get("org.bluez.GattCharacteristic1", {})
            if any(props.get(k) for k in ("Notifying", "NotifyAcquired", "WriteAcquired")):
                return True
    return False


def stream(mark_gaps=False, sensors=False):
    import dbus

    if not ADDRESS:
        raise ValueError("Set MUSE_ADDRESS to the headset Bluetooth address before starting capture.")
    bus = dbus.SystemBus()
    def interface(path, name):
        return dbus.Interface(bus.get_object("org.bluez", path), name)

    objects = interface("/", "org.freedesktop.DBus.ObjectManager").GetManagedObjects
    adapter_path = next((p for p, ifs in objects().items()
                         if ifs.get("org.bluez.Adapter1", {}).get("Powered")), None)
    if adapter_path is None:
        raise ValueError("Enable Bluetooth on the Raspberry Pi.")
    adapter = interface(adapter_path, "org.bluez.Adapter1")
    device_path = str(adapter_path) + "/dev_" + ADDRESS.replace(":", "_")
    device_if = "org.bluez.Device1"
    char_if = "org.bluez.GattCharacteristic1"
    adapter.SetDiscoveryFilter(dbus.Dictionary({"Transport": "le"}, signature="sv"))
    with ExitStack() as cleanup:
        def release(method):
            with suppress(dbus.DBusException):
                method(timeout=1)

        adapter.StartDiscovery()
        cleanup.callback(release, adapter.StopDiscovery)
        deadline = time.monotonic() + 11
        while device_if not in objects().get(device_path, {}):
            if time.monotonic() > deadline:
                raise ValueError(f"{DEVICE_NAME} was not found. Switch it on near the Pi and disconnect other receivers.")
            time.sleep(.15)
        device = interface(device_path, device_if)
        borrowed = bool(objects()[device_path][device_if].get("Connected"))
        if not borrowed:
            cleanup.callback(release, device.Disconnect)
            device.Connect(timeout=9)
        deadline = time.monotonic() + 5
        while True:
            tree = objects()
            if tree.get(device_path, {}).get(device_if, {}).get("ServicesResolved"):
                break
            if time.monotonic() >= deadline:
                raise ValueError("The Muse Bluetooth services did not become ready.")
            time.sleep(.1)
        paths = {str(ifs[char_if]["UUID"]): p for p, ifs in tree.items()
                 if str(p).startswith(device_path + "/") and char_if in ifs}
        def characteristic(number):
            path = paths.get(UUID.format(number))
            if path is None:
                raise ValueError("Four classic Muse EEG characteristics were not found.")
            return interface(path, char_if)

        control = characteristic(1)
        def send(command):
            payload = command.encode("ascii") + b"\n"
            control.WriteValue(dbus.ByteArray(bytes([len(payload)]) + payload),
                               dbus.Dictionary({}, signature="sv"), timeout=2)

        if borrowed and has_active_channels(tree, device_path):
            raise ValueError(f"Another reader is using {DEVICE_NAME}. Waiting for its capture to finish.")
        if not borrowed:
            send("h")
        sockets = {}
        for idx in range(4):
            fd, _ = characteristic(idx + 3).AcquireNotify(dbus.Dictionary({}, signature="sv"))
            sock = cleanup.enter_context(socket.socket(fileno=fd.take()))
            sockets[sock] = idx
        if borrowed:
            # Only change headset settings after obtaining all four EEG
            # notification descriptors. Leave the pre-existing link up on exit.
            send("h")
            for sock in sockets:
                for _ in range(64):
                    if not select.select([sock], [], [], 0)[0]:
                        break
                    if not sock.recv(128):
                        raise ValueError("The Muse Bluetooth link closed.")
                else:
                    raise ValueError("Could not clear previously queued Muse packets.")
        extras = {}
        if sensors:
            for number in SENSOR_IDS:
                if UUID.format(number) not in paths:
                    continue
                try:
                    fd, _ = characteristic(number).AcquireNotify(dbus.Dictionary({}, signature="sv"))
                except dbus.DBusException:
                    continue
                extras[cleanup.enter_context(socket.socket(fileno=fd.take()))] = number
        for command in ("s", "p50" if any(n >= 15 for n in extras.values()) else "p21", "d"):
            send(command)

        groups = PacketGroup()
        while True:
            ready, _, _ = select.select([*sockets, *extras], [], [], 2)
            if not ready:
                raise ValueError("No EEG packets arrived from the Muse.")
            for sock in ready:
                packet = sock.recv(128)
                if sock in extras:
                    if not packet:
                        del extras[sock]
                    elif len(packet) == 20:
                        os.write(sys.stdout.fileno(), AUX_FRAME.pack(-32767, extras[sock], time.monotonic(), packet))
                    continue
                if not packet:
                    raise ValueError("The Muse Bluetooth link closed.")
                frame = groups.add(sockets[sock], packet)
                if frame is not None:
                    os.write(sys.stdout.fileno(), (GAP_ROW if mark_gaps and groups.gap else b"") + frame)


if __name__ == "__main__":
    def terminate(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    try:
        stream(mark_gaps="--mark-gaps" in sys.argv[1:], sensors="--sensors" in sys.argv[1:])
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(str(exc))
