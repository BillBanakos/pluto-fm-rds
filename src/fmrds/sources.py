"""IQ sources. read() returns one complex block, or None at the end."""

import time

import numpy as np
from scipy.signal import firwin

from .device import FULL_SCALE, Radio
from .dsp import (BITRATE, DEVIATION, FIR, FS_IQ, FS_MPX, OFFSET, PILOT,
                  rds_pulse)
from .rds import encode_station
from .scan import channel_powers, identify, is_clock_spur, survey

BLOCK = FS_IQ // 10       # 0.1 s


class PlutoSource:
    """One FM channel from the Pluto+. Finds the port and gain by itself."""

    def __init__(self, uri="auto", gain=None, port=0):
        self.radio = Radio(FS_IQ, 2_000_000, BLOCK, uri)
        self.gain = gain
        if port is not None and port not in self.radio.all_ports:
            raise SystemExit(f"RX{port + 1} is not available. The firmware "
                             "is in single-channel mode.")
        self.port = port
        self.freq = None

    def survey(self):
        """Scan the band, keep the best port, return the stations."""
        self.port, stations = survey(self.radio, self.gain, self.port)
        self.radio.set_block(BLOCK)
        return stations

    def tune(self, freq):
        """Tune to a station, choosing the stronger port if none is set."""
        self.freq = freq
        lo = freq - OFFSET
        if self.port is None:
            self.radio.use(self.radio.all_ports)
            for p in self.radio.ports:
                self.radio.set_gain(p, 30)
            self.radio.tune(lo)
            level = [channel_powers(x, lo, [freq])[0]
                     for x in self.radio.read()]
            self.port = self.radio.ports[int(np.argmax(level))]
            print(f"Using RX{self.port + 1}")
        self.radio.use([self.port])
        self.radio.set_gain(self.port, self.gain)   # None = AGC
        self.radio.tune(lo)

    def tune_best(self):
        """Tune to the strongest station that has a stereo pilot."""
        stations = self.survey()
        for freq, _ in stations:
            self.tune(freq)
            if identify(self, 1.5, need_name=False)[1]:
                break
        else:
            real = [f for f, _ in stations if not is_clock_spur(f)]
            self.tune((real or [stations[0][0]])[0])
            print("No stereo pilot found. Reception is poor: extend the "
                  "antenna and move it\nto a window, away from the laptop.")
        print(f"Tuned to {self.freq / 1e6:.1f} MHz")
        return self.freq

    def read(self):
        data = self.radio.read()
        return data[self.radio.ports.index(self.port)]

    def close(self):
        self.radio.close()


class FileSource:
    """Replay a capture made with `fmrds capture`."""

    def __init__(self, path, realtime=False):
        with np.load(path) as d:
            self.iq, self.freq = d["iq"], float(d["freq"])
        self.pos = 0
        self.realtime = realtime
        self.start = time.monotonic()

    def read(self):
        part = self.iq[self.pos:self.pos + BLOCK]
        if len(part) < BLOCK:
            return None
        self.pos += BLOCK
        _pace(self)
        part = part.astype(np.float32) / FULL_SCALE
        return part[:, 0] + 1j * part[:, 1]

    def close(self):
        pass


def _pace(src):
    if src.realtime:
        wait = src.start + src.pos / FS_IQ - time.monotonic()
        if wait > 0:
            time.sleep(wait)


def make_mpx(left, right, bits, rds_level=0.04, rds_phase=0.0):
    """Stereo multiplex, 1.0 = 75 kHz deviation. bits repeat as needed."""
    n = len(left)
    t = np.arange(n) / FS_MPX
    a = 2 * np.pi * PILOT * t
    mpx = 0.86 * ((left + right) / 2 + (left - right) / 2 * np.sin(2 * a))
    mpx += 0.10 * np.sin(a)

    count = int(n / FS_MPX * BITRATE) + 1
    data = np.resize(np.asarray(bits), count)
    symbols = 2 * (np.cumsum(data) % 2) - 1          # differential encoding
    td = 1 / BITRATE
    half = int(2 * td * FS_MPX)
    base = np.zeros(n + 4 * half)
    window = np.arange(-half, half + 1)
    for k, s in enumerate(symbols):
        for sign, when in ((s, k * td), (-s, (k + 0.5) * td)):
            centre = round(when * FS_MPX)
            base[centre + half + window] += sign * rds_pulse(
                (centre + window) / FS_MPX - when)
    base = base[half:half + n]
    return mpx + rds_level * base / np.abs(base).max() * np.cos(
        3 * a + rds_phase)


class SimSource:
    """A complete simulated FM station with stereo audio and RDS."""

    def __init__(self, seconds=20.0, cnr_db=30.0, ps="PLUTO+FM",
                 rt="Simulated station: stereo and RDS decoded from raw IQ",
                 pi=0x1234, left=None, right=None, rds_phase=0.0,
                 clock_ppm=0.0, loop=False, realtime=False, seed=0):
        n = round(seconds * 10) * (FS_MPX // 10)
        t = np.arange(n) / FS_MPX
        if left is None:
            left, right = _tune(t)
        mpx = make_mpx(left, right, encode_station(pi, ps, rt),
                       rds_phase=rds_phase)
        if clock_ppm:                    # receiver clock error
            mpx = np.interp(t * (1 + clock_ppm * 1e-6), t, mpx)
        phase = np.cumsum(mpx) * DEVIATION / FS_MPX
        self.base = np.exp(2j * np.pi * (phase % 1)).astype(np.complex64)
        up = FS_IQ // FS_MPX
        self.up = up
        self.interp = FIR((up * firwin(161, 144e3, fs=FS_IQ)
                           ).astype(np.float32))
        # CNR is defined in a 200 kHz channel.
        self.sigma = 10 ** (-cnr_db / 20) * np.sqrt(FS_IQ / 200e3)
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.loop = loop
        self.realtime = realtime
        self.start = time.monotonic()

    def read(self):
        m = BLOCK // self.up
        i = self.pos // self.up
        if i + m > len(self.base):
            if not self.loop:
                return None
            i %= len(self.base)
        x = np.zeros(BLOCK, np.complex64)
        x[::self.up] = self.base[i:i + m]
        x = self.interp(x)
        n = self.pos + np.arange(BLOCK)
        x = x * np.exp(2j * np.pi * ((n * OFFSET / FS_IQ) % 1))
        noise = self.rng.standard_normal(2 * BLOCK, np.float32)
        x = x + self.sigma / np.sqrt(2) * noise.view(np.complex64)
        self.pos += BLOCK
        _pace(self)
        return (0.3 * x).astype(np.complex64)

    def close(self):
        pass


def _tune(t):
    """Arpeggio on the left, slow chord on the right."""
    notes = 220 * 2 ** (np.array([0, 3, 7, 12, 15, 12, 7, 3]) / 12)
    step = 0.25
    f = notes[(t / step).astype(int) % len(notes)]
    env = np.exp(-6 * (t % step)) * np.minimum(1, (t % step) / 0.005)
    left = 0.7 * env * np.sin(2 * np.pi * f * (t % step))
    right = 0.2 * sum(np.sin(2 * np.pi * x * t) for x in (220, 261.63, 329.63))
    return left, right * (0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t))


class SimBand:
    """A few simulated stations that can be tuned like the Pluto."""

    NAMES = {91.0e6: "PATRAS 1", 93.0e6: "PLUTO+FM", 104.8e6: "IONIAN"}

    def __init__(self):
        self.stations = {
            f: SimSource(seconds=10, ps=n, rt=f"Simulated station {n}",
                         pi=0x1000 + i, loop=True)
            for i, (f, n) in enumerate(self.NAMES.items())}
        self.rng = np.random.default_rng(0)
        self.freq = None
        self.realtime = True

    def survey(self):
        return [(f, 20.0) for f in self.stations]

    def tune(self, freq):
        self.freq = freq
        self.pos, self.start = 0, time.monotonic()

    def read(self):
        self.pos += BLOCK
        _pace(self)
        src = self.stations.get(self.freq)
        if src:
            return src.read()
        noise = self.rng.standard_normal(2 * BLOCK, np.float32)
        return 0.1 * noise.view(np.complex64)

    def close(self):
        pass
