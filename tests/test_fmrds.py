import json
import wave
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from fmrds.cli import main
from fmrds import device
from fmrds.device import FULL_SCALE, rank
from fmrds.dsp import FS_AUDIO, FS_IQ, FS_MPX, Receiver
from fmrds.rds import (OFFSETS, Decoder, checkword, encode_group,
                       encode_station, offset_name)
from fmrds.scan import (channel_powers, choose_port, find_stations,
                        is_clock_spur)
from fmrds.sources import PlutoSource, SimSource


def receive(src):
    rx, dec, audio, outs = Receiver(), Decoder(), [], []
    while (iq := src.read()) is not None:
        out = rx(iq)
        dec.feed(out.bits, out.reliability)
        audio.append(out.audio)
        outs.append(out)
    return np.concatenate(audio), dec, outs


def level(x, f):
    t = np.arange(len(x)) / FS_AUDIO
    w = np.hanning(len(x))
    return 20 * np.log10(2 * abs(np.sum(x * w * np.exp(-2j * np.pi * f * t)))
                         / w.sum() + 1e-12)


def test_offset_words():
    for name, off in OFFSETS.items():
        assert offset_name(0xBEEF << 10 | checkword(0xBEEF) ^ off) == name


def test_single_and_double_bit_errors_are_detected():
    word = 0x1234 << 10 | checkword(0x1234) ^ OFFSETS["A"]
    for i in range(26):
        assert offset_name(word ^ 1 << i) != "A"
        for j in range(i):
            assert offset_name(word ^ 1 << i ^ 1 << j) != "A"


def test_decoder_locks_mid_stream():
    dec = Decoder()
    dec.feed((encode_station(0xABCD, "PATRAS", "Hello from the lab") * 2)[37:])
    assert (dec.pi, dec.ps, dec.rt) == (0xABCD, "PATRAS  ",
                                        "Hello from the lab")


def test_random_bits_do_not_produce_a_station():
    dec = Decoder()
    dec.feed(np.random.default_rng(3).integers(0, 2, 60 * 1187))
    assert dec.ps == "" and dec.rt == ""


def test_clock_time():
    # MJD 61397 = 23 Dec 2026, 18:35 UTC, local offset +2 h
    mjd, hour, minute = 61397, 18, 35
    b = 0x4000 | mjd >> 15
    c = (mjd & 0x7FFF) << 1 | hour >> 4
    d = (hour & 15) << 12 | minute << 6 | 4
    dec = Decoder()
    dec.feed(encode_group(0x1234, b, c, d) * 3)
    assert dec.clock.strftime("%Y-%m-%d %H:%M") == "2026-12-23 20:35"
    assert dec.clock.utcoffset() == timedelta(hours=2)


@pytest.mark.parametrize("rds_phase,ppm", [(0, 0), (np.pi / 2, 0), (1.0, 50),
                                           (0, -50)])
def test_full_chain(rds_phase, ppm):
    _, dec, outs = receive(SimSource(seconds=6, rds_phase=rds_phase,
                                     clock_ppm=ppm))
    assert dec.pi == 0x1234
    assert dec.ps == "PLUTO+FM"
    assert dec.rt.startswith("Simulated station")
    assert dec.block_error_rate == 0
    assert all(o.stereo for o in outs[2:])


def test_stereo_separation():
    t = np.arange(2 * FS_MPX) / FS_MPX
    left = 0.8 * np.sin(2 * np.pi * 1000 * t)
    audio, _, _ = receive(SimSource(seconds=2, cnr_db=50, left=left,
                                    right=np.zeros_like(left)))
    audio = audio[FS_AUDIO // 2:]
    assert level(audio[:, 0], 1000) > -5
    assert level(audio[:, 0], 1000) - level(audio[:, 1], 1000) > 40


def test_noise_gives_mono_and_no_rds():
    rng = np.random.default_rng(0)
    rx, dec = Receiver(), Decoder()
    for _ in range(20):
        n = FS_IQ // 10
        out = rx(0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)))
        dec.feed(out.bits, out.reliability)
        assert not out.stereo
    assert dec.ps == ""


def test_station_search():
    iq = SimSource(seconds=1).read()             # carrier at LO + 300 kHz
    grid = np.arange(983, 998) * 1e5
    found = find_stations(grid, channel_powers(iq, 98.7e6, grid))
    assert [f for f, _ in found] == [99.0e6]


def test_listen_capture_and_replay(tmp_path, capsys):
    cap, wav = tmp_path / "c.npz", tmp_path / "a.wav"
    main(["capture", "--sim", "--seconds", "4", "--out", str(cap)])
    main(["listen", "--file", str(cap), "--mute", "--wav", str(wav)])
    assert "PLUTO+FM" in capsys.readouterr().out
    with wave.open(str(wav)) as f:
        assert f.getnframes() == 4 * FS_AUDIO and f.getnchannels() == 2


def test_pluto_is_found_on_usb_first():
    both = {"ip:pluto.local": "192.168.2.1 (Analog Devices PlutoSDR Rev.C)",
            "usb:4.2.5": "0456:b673 (Analog Devices Inc. PlutoSDR)"}
    assert rank(both) == ["usb:4.2.5", "ip:pluto.local"]
    assert rank({"usb:1.2.3": "Some other device"}) == []


class FakePluto:
    """Stand-in for pyadi-iio with FM stations on one RX port."""

    sample_rate = rx_rf_bandwidth = rx_buffer_size = 0
    rx_lo = 100e6

    def __init__(self, stations, port, two_ports=True):
        self.stations = [(f, a, SimSource(seconds=6, cnr_db=200, ps=ps,
                                          loop=True))
                         for f, a, ps in stations]
        self.port, self.two = port, two_ports
        self.rng = np.random.default_rng(0)

    def rx_destroy_buffer(self):
        pass

    def rx(self):
        if not self.two and len(self.rx_enabled_channels) > 1:
            raise OSError("no such channel")
        n = self.rx_buffer_size
        t = np.arange(n) / FS_IQ
        out = []
        for ch in self.rx_enabled_channels:
            x = 2e-5 * (self.rng.standard_normal(n)
                        + 1j * self.rng.standard_normal(n))
            spur = round(self.rx_lo / FS_IQ) * FS_IQ - self.rx_lo
            x = x + 3e-5 * np.exp(2j * np.pi * spur * t)     # clock leakage
            if ch == self.port:
                for f, a, src in self.stations:
                    if abs(f - self.rx_lo) < 1.1e6:
                        shift = f - self.rx_lo - 300e3
                        x = x + a * src.read()[:n] * np.exp(
                            2j * np.pi * shift * t)
            if getattr(self, f"gain_control_mode_chan{ch}") == "manual":
                g = 10 ** (getattr(self, f"rx_hardwaregain_chan{ch}") / 20)
            else:
                g = 0.3 / np.abs(x).max()
            x = x * g * FULL_SCALE
            out.append(np.round(np.clip(x.real, -2048, 2047))
                       + 1j * np.round(np.clip(x.imag, -2048, 2047)))
        return out if len(out) > 1 else out[0]


STATIONS = [(89.3e6, 0.003, "ALPHA"), (89.7e6, 0.02, "BRAVO"),
            (101.1e6, 0.3, "CHARLIE")]


@pytest.mark.parametrize("port,two", [(0, True), (1, True), (0, False)])
def test_scan_on_the_antenna_port(monkeypatch, tmp_path, capsys, port, two):
    fake = FakePluto(STATIONS, port, two)
    monkeypatch.setattr(device, "connect", lambda uri: (fake, "usb:4.2.5"))
    monkeypatch.setattr(device, "LOG_DIR", tmp_path)
    main(["scan", "--port", str(port + 1)])
    text = capsys.readouterr().out
    for f, _, name in STATIONS:
        assert any(f"{f / 1e6:.1f}" in row and name in row
                   for row in text.splitlines()), text
    assert "3 stations, 3 with an RDS name" in text
    assert (tmp_path / "last_survey.json").exists()


def test_strongest_station_is_chosen(monkeypatch, tmp_path):
    fake = FakePluto(STATIONS, 0)
    monkeypatch.setattr(device, "connect", lambda uri: (fake, "usb:4.2.5"))
    monkeypatch.setattr(device, "LOG_DIR", tmp_path)
    src = PlutoSource()
    assert src.tune_best() == pytest.approx(101.1e6)
    assert src.port == 0


def test_missing_antenna_is_explained(monkeypatch, tmp_path):
    fake = FakePluto([], 0)
    monkeypatch.setattr(device, "connect", lambda uri: (fake, "usb:4.2.5"))
    monkeypatch.setattr(device, "LOG_DIR", tmp_path)
    with pytest.raises(SystemExit, match="No FM signal"):
        PlutoSource().survey()


def test_measured_survey_uses_the_port_with_the_antenna():
    d = json.loads((Path(__file__).parent / "measured_survey.json")
                   .read_text())
    power = {int(k): np.array(v) for k, v in d["power"].items()}
    gain = {int(k): v for k, v in d["gain"].items()}
    port, _ = choose_port(power, gain)
    assert port == 0
    best = [f for f, _ in find_stations(np.array(d["grid"]), power[0])]
    assert set(best[:2]) == {91.0e6, 93.0e6}
    # The strongest "stations" on the open port are all clock harmonics.
    open_port = find_stations(np.array(d["grid"]), power[1])
    assert all(is_clock_spur(f) for f, _ in open_port[:4])


def test_name_is_decoded_in_strong_noise():
    _, dec, _ = receive(SimSource(seconds=12, cnr_db=11))
    assert dec.ps == "PLUTO+FM" and dec.pi == 0x1234


def test_one_symbol_error_is_repaired():
    bits = np.array(encode_station(0xABCD, "PATRAS", "Hello") * 2)
    soft = np.ones(len(bits))
    for k in range(200, len(bits) - 2, 60):       # about one per two blocks
        bits[k:k + 2] ^= 1
        soft[k] = 0.1
    dec = Decoder()
    dec.feed(bits, soft)
    assert dec.ps == "PATRAS  " and dec.block_error_rate == 0


def test_random_soft_bits_do_not_produce_a_station():
    rng = np.random.default_rng(5)
    n = 120 * 1187
    dec = Decoder()
    dec.feed(rng.integers(0, 2, n), rng.random(n))
    assert dec.ps == "" and dec.rt == ""


def test_window_scans_and_tunes(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(device, "LOG_DIR", tmp_path)
    from pyqtgraph.Qt import QtCore

    from fmrds.gui import run
    from fmrds.sources import SimBand
    seen = {}

    def script(ui):
        def click():
            assert ui["box"].count() == 3
            ui["box"].itemClicked.emit(ui["box"].item(2))

        def after_click():
            seen["click"] = (ui["state"]["freq"], ui["name"].text())
            ui["next"].click()                      # wraps to the first

        def after_next():
            seen["next"] = (ui["state"]["freq"], ui["name"].text())
            ui["dial"].setValue(99.9)

        def after_dial():
            seen["dial"] = ui["state"]["freq"]
            ui["finish"]()

        for when, call in ((6000, click), (10000, after_click),
                           (14000, after_next), (15500, after_dial)):
            QtCore.QTimer.singleShot(when, call)

    run(SimBand, on_ready=script, quit_after=30)
    assert seen["click"] == (104.8e6, "IONIAN  ")
    assert seen["next"] == (91.0e6, "PATRAS 1")
    assert seen["dial"] == pytest.approx(99.9e6)
    assert (tmp_path / "stations.json").exists()
