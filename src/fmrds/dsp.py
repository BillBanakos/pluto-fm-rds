"""IQ -> FM multiplex (MPX) -> stereo audio and RDS bits.

Rates: IQ 2.304 MSPS, MPX 288 kSPS, audio 48 kSPS, RDS baseband 24 kSPS.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, firwin, lfilter

FS_IQ = 2_304_000
FS_MPX = 288_000
FS_AUDIO = 48_000
FS_RDS = 24_000
OFFSET = 300_000          # the LO sits this far below the station
IF_CUTOFF = 100_000.0     # half width of the channel filter
DEVIATION = 75_000.0
PILOT = 19_000.0
BITRATE = PILOT / 16      # 1187.5 bit/s


class FIR:
    """Streaming FIR filter with decimation."""

    def __init__(self, taps, decim=1):
        self.taps = np.asarray(taps)
        self.decim = decim
        self.tail = np.zeros(len(self.taps) - 1)

    def __call__(self, x):
        if len(x) % self.decim:
            raise ValueError("block length must be a multiple of decim")
        x = np.concatenate([self.tail, x])
        self.tail = x[len(x) - len(self.taps) + 1:]
        return fftconvolve(x, self.taps, mode="valid")[::self.decim]


class Delay:
    def __init__(self, n):
        self.tail = np.zeros(n)

    def __call__(self, x):
        x = np.concatenate([self.tail, x])
        n = len(self.tail)
        self.tail = x[len(x) - n:]
        return x[:len(x) - n]


def rds_pulse(t):
    """RDS shaping pulse: inverse transform of cos(pi f td / 4), |f| < 2/td."""
    td = 1 / BITRATE
    b = 2 / td
    return (np.sinc(2 * b * (t + td / 8)) + np.sinc(2 * b * (t - td / 8))) / 2


class FMDemod:
    """Shift, channel filter, and frequency discriminator."""

    def __init__(self, offset=OFFSET):
        self.step = offset / FS_IQ
        self.phase = 0.0
        self.channel = FIR(firwin(301, IF_CUTOFF, fs=FS_IQ).astype(np.float32),
                           FS_IQ // FS_MPX)
        self.last = 1 + 0j

    def __call__(self, iq):
        n = np.arange(len(iq))
        lo = np.exp(-2j * np.pi * ((self.phase + self.step * n) % 1))
        self.phase = (self.phase + self.step * len(iq)) % 1
        x = self.channel((iq * lo).astype(np.complex64))
        prev = np.concatenate([[self.last], x[:-1]])
        self.last = x[-1]
        return np.angle(x * prev.conj()) * FS_MPX / (2 * np.pi * DEVIATION)


class RDSDemod:
    """RDS baseband -> (bits, symbol reliability).

    The matched filter output energy has a spectral line at the bit rate. Its
    phase gives the sampling instant. The BPSK axis comes from the mean of the
    squared symbols. Differential decoding removes the sign ambiguity.
    """

    def __init__(self):
        td = 1 / BITRATE
        half = round(2.5 * td * FS_RDS)
        t = np.arange(-half, half + 1) / FS_RDS
        taps = rds_pulse(t) - rds_pulse(t + td / 2)
        self.matched = FIR(taps / np.sum(taps**2))
        self.n = 0                # index of the next input sample
        self.k = 0                # index of the next bit
        self.line = 0j
        self.clock = 0.0          # timing phase in bits, unwrapped
        self.square = 0j
        self.axis = 0.0
        self.prev_bit = 0
        self.keep = np.zeros(0, complex)
        self.symbols = np.zeros(0, complex)

    def __call__(self, z):
        y = self.matched(z)
        n = self.n + np.arange(len(y))
        spin = np.exp(-2j * np.pi * ((n * BITRATE / FS_RDS) % 1))
        self.line = 0.8 * self.line + np.sum(np.abs(y)**2 * spin)
        clock = -np.angle(self.line) / (2 * np.pi)
        self.clock = clock + round(self.clock - clock)

        # Keep some old samples so no strobe falls between two calls.
        self.keep = np.concatenate([self.keep, y])[-(len(y) + 64):]
        self.n += len(y)
        first = self.n - len(self.keep)
        rate = FS_RDS / BITRATE
        end = int(np.floor((self.n - 2) / rate - self.clock))
        start = max(self.k, int(np.ceil(first / rate - self.clock)))
        k = np.arange(start, end + 1)
        self.k = max(self.k, end + 1)
        if not len(k):
            return np.zeros(0, int), np.zeros(0)
        pos = (k + self.clock) * rate - first
        i = np.clip(pos.astype(int), 0, len(self.keep) - 2)
        frac = pos - i
        s = self.keep[i] * (1 - frac) + self.keep[i + 1] * frac

        self.square = 0.8 * self.square + np.sum(s**2)
        axis = np.angle(self.square) / 2
        self.axis = axis + np.pi * round((self.axis - axis) / np.pi)
        self.symbols = s * np.exp(-1j * self.axis)
        hard = (self.symbols.real > 0).astype(int)
        bits = hard ^ np.concatenate([[self.prev_bit], hard[:-1]])
        self.prev_bit = hard[-1]
        return bits, np.abs(self.symbols.real)


@dataclass
class Output:
    audio: np.ndarray      # (n, 2) float, 48 kSPS
    bits: np.ndarray
    reliability: np.ndarray
    mpx: np.ndarray
    symbols: np.ndarray    # derotated RDS symbols
    pilot: float           # pilot level, fraction of 75 kHz (nominal 0.08-0.10)
    stereo: bool


class Receiver:
    """Full chain. Feed IQ blocks whose length is a multiple of 96."""

    def __init__(self, offset=OFFSET, deemphasis=50e-6):
        self.demod = FMDemod(offset)
        n = 3001
        m = np.arange(n) - (n - 1) / 2
        self.pilot = FIR(2 * firwin(n, 150, fs=FS_MPX)
                         * np.exp(2j * np.pi * PILOT / FS_MPX * m))
        self.delay = Delay((n - 1) // 2)
        audio = firwin(241, 16.5e3, fs=FS_MPX)
        self.sum_lpf = FIR(audio, FS_MPX // FS_AUDIO)
        self.diff_lpf = FIR(audio, FS_MPX // FS_AUDIO)
        k = 2 * FS_MPX * deemphasis
        self.de = ([1 / (1 + k)] * 2, [1, (1 - k) / (1 + k)])
        self.zi = [np.zeros(1), np.zeros(1)]
        self.rds_lpf = FIR(firwin(481, 4e3, fs=FS_MPX), FS_MPX // FS_RDS)
        self.rds = RDSDemod()
        self.mono = False         # True forces mono audio

    def __call__(self, iq) -> Output:
        mpx = self.demod(iq)
        p = self.pilot(mpx)
        x = self.delay(mpx)

        # The pilot is sin(a), so its analytic signal is -j exp(ja).
        level = np.abs(p)
        carrier = 1j * p / (level + 1e-12)              # exp(ja)
        mean = float(level.mean())
        stereo = 0.04 < mean < 0.2 and level.std() < 0.3 * mean

        total, self.zi[0] = lfilter(*self.de, x, zi=self.zi[0])
        diff, self.zi[1] = lfilter(*self.de, 2 * x * (carrier**2).imag,
                                   zi=self.zi[1])
        total, diff = self.sum_lpf(total), self.diff_lpf(diff)
        if self.mono or not stereo:
            diff = np.zeros_like(diff)
        audio = np.stack([total + diff, total - diff], axis=1) / 0.9

        z = self.rds_lpf(x * (carrier**3).conj())
        bits, soft = self.rds(z)
        if not stereo:                  # no pilot, no RDS carrier reference
            bits, soft = bits[:0], soft[:0]
        return Output(audio, bits, soft, mpx, self.rds.symbols, mean, stereo)
