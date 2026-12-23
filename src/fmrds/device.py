"""Find, open and configure the Pluto+ without user input."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

FULL_SCALE = 2048.0          # AD936x samples are 12 bit
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

HELP = """Cannot load the Pluto driver: {}
1. python -m pip install pyadi-iio pylibiio==0.25
2. On Windows, install libiio 0.25 (libiio-setup.exe) from
   https://github.com/analogdevicesinc/libiio/releases"""


def save_log(name, data):
    """Write logs/<name>.json. A failed log never stops the program."""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        data = {"time": datetime.now().isoformat(timespec="seconds"), **data}
        (LOG_DIR / f"{name}.json").write_text(
            json.dumps(data, indent=1, default=float), encoding="utf-8")
    except OSError:
        pass


def rank(contexts):
    """Pluto addresses from {uri: description}. USB first, then network."""
    found = [uri for uri, text in contexts.items() if "pluto" in text.lower()]
    return sorted(found, key=lambda uri: not uri.startswith("usb:"))


def connect(uri="auto", wait_s=40):
    """Return (pyadi-iio device, uri). Waits while the radio boots."""
    try:
        import adi
        import iio
    except (ImportError, OSError, TypeError, AttributeError) as exc:
        raise SystemExit(HELP.format(exc)) from exc

    deadline = time.monotonic() + wait_s
    told = False
    while True:
        tried = rank(iio.scan_contexts()) if uri == "auto" else [uri]
        for address in tried:
            try:
                return adi.ad9361(uri=address), address
            except Exception:        # pyadi-iio raises a plain Exception
                continue
        if time.monotonic() > deadline:
            break
        if not told:
            print("Waiting for the Pluto (plug it in, or let it boot)...")
            told = True
        time.sleep(2)
    if tried:
        raise SystemExit(f"The Pluto at {', '.join(tried)} does not open. "
                         "Close other SDR programs, or replug it.")
    raise SystemExit("No Pluto found. Check the USB cable and port.")


class Radio:
    """Receive-only access to all RX ports.

    use() selects the ports to stream. One port halves the USB load.
    """

    def __init__(self, rate, bandwidth, block, uri="auto"):
        self.sdr, self.uri = connect(uri)
        self.sdr.sample_rate = int(rate)
        self.sdr.rx_rf_bandwidth = int(bandwidth)
        self.sdr.rx_buffer_size = int(block)
        self.gains = {}
        try:
            self._start([0, 1])
        except Exception:            # 1R1T firmware
            self._start([0])
        try:                         # keep the unused transmitter quiet
            self.sdr.tx_hardwaregain_chan0 = -89
            self.sdr.tx_hardwaregain_chan1 = -89
        except Exception:
            pass
        self.all_ports = list(self.ports)
        print(f"Connected to Pluto at {self.uri}, "
              f"{len(self.ports)} RX port(s)")

    def _start(self, ports):
        self.sdr.rx_destroy_buffer()
        self.sdr.rx_enabled_channels = ports
        self.ports = ports
        for port in ports:
            self.set_gain(port, 40)
        data = self.read()
        if len(data) != len(ports):
            raise RuntimeError("unexpected channel count")

    def use(self, ports):
        """Stream only these ports."""
        self.sdr.rx_destroy_buffer()
        # pyadi-iio enables channels but never disables them again.
        adc = getattr(self.sdr, "_rxadc", None)
        if adc:
            for name in self.sdr._rx_channel_names:
                channel = adc.find_channel(name)
                if channel is not None:
                    channel.enabled = False
        self.sdr.rx_enabled_channels = list(ports)
        self.ports = list(ports)

    def set_gain(self, port, db):
        """Manual gain in dB, or None for the hardware AGC."""
        mode = "slow_attack" if db is None else "manual"
        setattr(self.sdr, f"gain_control_mode_chan{port}", mode)
        if db is not None:
            setattr(self.sdr, f"rx_hardwaregain_chan{port}", db)
        self.gains[port] = db

    def set_rate(self, rate, bandwidth, block):
        self.sdr.rx_destroy_buffer()
        self.sdr.sample_rate = int(rate)
        self.sdr.rx_rf_bandwidth = int(bandwidth)
        self.sdr.rx_buffer_size = int(block)

    def set_block(self, n):
        self.sdr.rx_destroy_buffer()
        self.sdr.rx_buffer_size = int(n)

    def tune(self, lo):
        try:
            self.sdr.rx_lo = int(lo)
        except OSError as exc:
            raise SystemExit(
                f"The Pluto cannot tune to {lo / 1e6:.1f} MHz. Its firmware "
                "must be in AD9361 mode.") from exc
        self.flush()

    def flush(self, discard=2):
        """Drop samples taken before the last change of settings."""
        self.sdr.rx_destroy_buffer()
        for _ in range(discard):
            self.sdr.rx()

    def read(self):
        data = self.sdr.rx()
        data = data if isinstance(data, (list, tuple)) else [data]
        return [np.asarray(x, np.complex64) / FULL_SCALE for x in data]

    def close(self):
        self.sdr.rx_destroy_buffer()


def peak(x):
    """Largest I or Q magnitude, 1.0 = full scale."""
    return float(max(np.abs(x.real).max(), np.abs(x.imag).max()))
