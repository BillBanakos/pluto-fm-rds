"""Automatic setup: choose the RX port and gain, find stations, read names."""

import time

import numpy as np
from scipy.signal import welch

from .device import peak, save_log
from .dsp import FS_IQ, Receiver
from .rds import Decoder

STEP = 1.6e6
FAST_BLOCK = FS_IQ // 50          # 20 ms per step while sweeping


def channel_powers(iq, centre, grid):
    """Power in dB within +-45 kHz of each grid frequency."""
    f, p = welch(iq, FS_IQ, nperseg=4096, return_onesided=False)
    f = f + centre
    df = FS_IQ / 4096
    return np.array([10 * np.log10(p[np.abs(f - g) < 45e3].sum() * df + 1e-20)
                     for g in grid])


def is_clock_spur(freq):
    """True near a harmonic of the sample clock, which leaks into the RX."""
    return abs(freq - round(freq / FS_IQ) * FS_IQ) < 80e3


def choose_port(power, gains):
    """Port with the most signal at the connector.

    Levels are divided by the gain first. An open port reaches a high gain
    and then shows clock spurs, which must not count as signal.
    """
    level = {p: 10 * np.log10(np.mean(10 ** ((power[p] - gains[p]) / 10)))
             for p in power}
    return max(level, key=level.get), level


def find_stations(grid, power, margin_db=6.0, limit=30):
    """Local maxima (+-200 kHz) above the quietest channels, strongest first.

    The margin is small because a crowded band has few quiet channels. The
    pilot tone confirms each station later.
    """
    floor = np.percentile(power, 5)
    found = []
    for i, p in enumerate(power):
        if p >= floor + margin_db and p == power[max(0, i - 2):i + 3].max():
            found.append((float(grid[i]), float(p - floor)))
    return sorted(found, key=lambda s: -s[1])[:limit]


def sweep(radio, start=87.5e6, stop=108e6):
    """Return grid, {port: power}, {port: peak} for the whole band."""
    grid = np.arange(round(start / 1e5), round(stop / 1e5) + 1) * 1e5
    power = {p: np.full(len(grid), -200.0) for p in radio.ports}
    peaks = {p: 0.0 for p in radio.ports}
    centre = start + STEP / 2
    while centre - STEP / 2 <= stop:
        # Tune off the 100 kHz grid so the DC spur stays between channels.
        lo = centre + 50e3
        radio.tune(lo)
        use = np.abs(grid - centre) <= STEP / 2 + 1
        reads = [radio.read() for _ in range(5)]
        for k, port in enumerate(radio.ports):
            # The median over reads ignores short interference bursts.
            power[port][use] = np.median(
                [channel_powers(r[k], lo, grid[use]) for r in reads], axis=0)
            peaks[port] = max(peaks[port],
                              float(np.median([peak(r[k]) for r in reads])))
        centre += STEP
    return grid, power, peaks


def survey(radio, gain=None, port=None):
    """Sweep with automatic gain. Return (best port, [(freq, level)])."""
    print("Scanning 87.5 to 108 MHz...")
    radio.use(radio.all_ports if port is None else [port])
    radio.set_block(FAST_BLOCK)
    for p in radio.ports:
        radio.set_gain(p, 40 if gain is None else gain)
    log = {"uri": radio.uri, "passes": []}
    for _ in range(5):
        grid, power, peaks = sweep(radio)
        log["passes"].append({"gain": dict(radio.gains), "peak": dict(peaks)})
        changed = False
        for p in radio.ports:
            now = radio.gains[p]
            new = now
            if gain is None and peaks[p] > 0.6:
                new = max(0, now - 15)
            elif gain is None and peaks[p] < 0.06:
                new = min(70, now + 15)
            if new != now:
                radio.set_gain(p, new)
                changed = True
        if not changed:
            break

    best, level = choose_port(power, radio.gains)
    top = max(level.values())
    for p in radio.ports if port is None else []:
        note = ", overloaded" if peaks[p] > 0.9 else ""
        print(f"  RX{p + 1}: {round(level[p] - top):+d} dB signal at the connector "
              f"(gain {radio.gains[p]} dB{note})")
    if port is not None:
        best = port
    stations = find_stations(grid, power[best])
    log.update(input_level=level, port=best, grid=grid.tolist(),
               gain=dict(radio.gains),
               power={p: np.round(power[p], 1).tolist() for p in power},
               candidates=stations)
    save_log("last_survey", log)
    if port is None and len(radio.ports) > 1:
        print(f"  Using RX{best + 1}")
    if all(is_clock_spur(f) for f, _ in stations):
        raise SystemExit(
            "No FM signal. Check that the antenna is screwed on RX1, fully "
            "extended, and near a window.")
    return best, stations


def identify(source, seconds=12.0, need_name=True):
    """Decode a tuned source. Return (decoder, stereo, report)."""
    rx, dec = Receiver(), Decoder()
    pilot, levels, blocks = 0, [], 0
    start = None
    for i in range(round(seconds * 10)):
        iq = source.read()
        if iq is None:
            break
        if start is None:
            start = time.monotonic()      # after the first block arrived
        blocks = i
        out = rx(iq)
        pilot += out.stereo
        levels.append(out.pilot)
        dec.feed(out.bits, out.reliability)
        if i >= 7 and pilot == 0:
            break                         # not a stereo broadcast
        if pilot >= 3 and (not need_name or
                           (dec.ps.strip() and dec.pi is not None)):
            break
    elapsed = time.monotonic() - start if start else 0
    report = dict(seconds=blocks / 10, elapsed=elapsed, groups=dec.groups,
                  synced=dec.synced, pilot=float(np.median(levels or [0])))
    return dec, pilot >= 3, report
