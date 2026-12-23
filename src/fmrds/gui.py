"""FM radio window: pick a station, listen, and watch the signal."""

import json
import queue

import numpy as np
from scipy.signal import welch

from . import device
from .dsp import FS_MPX, Receiver
from .rds import PTY, Decoder
from .scan import identify, is_clock_spur

BANDS = [(0, 15, "Mono L+R", "#4c9be8"), (18.5, 19.5, "Pilot", "#f2b134"),
         (23, 53, "Stereo L-R", "#5fbf7f"), (54.6, 59.4, "RDS", "#e8685a")]
STYLE = """
QWidget { background: #14171c; color: #e6edf3; font-size: 14px; }
QPushButton { background: #252b34; border: 1px solid #3a424d;
              border-radius: 4px; padding: 8px; }
QPushButton:hover { background: #303845; }
QPushButton:disabled { color: #6b7480; }
QDoubleSpinBox { background: #0d1014; border: 1px solid #3a424d;
                 font-size: 30px; font-weight: bold; padding: 6px; }
QListWidget { background: #0d1014; border: 1px solid #3a424d;
              font-size: 16px; }
QListWidget::item { padding: 7px; }
QListWidget::item:selected { background: #2d5f93; color: white; }
QCheckBox::indicator { width: 15px; height: 15px; background: #0d1014;
                       border: 1px solid #8b949e; border-radius: 3px; }
QCheckBox::indicator:checked { background: #4c9be8; }
"""


def load_stations():
    try:
        data = json.loads((device.LOG_DIR / "stations.json").read_text(
            encoding="utf-8"))
        return ({float(k): v for k, v in data["stations"].items()},
                data.get("last"))
    except (OSError, ValueError, KeyError, AttributeError):
        return {}, None


def run(open_radio, player=None, freq=None, tunable=True, remember=True,
        quit_after=None, screenshot=None, on_ready=None):
    """open_radio() returns a source. It is called in the worker thread."""
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtWidgets

    stations, last = load_stations() if remember else ({}, None)
    commands = queue.Queue()

    class Worker(QtCore.QThread):
        result = QtCore.Signal(object)
        status = QtCore.Signal(str)
        tuned = QtCore.Signal(float)
        found = QtCore.Signal(float)
        scanning = QtCore.Signal(bool)
        mono = False

        def run(self):
            source = None
            try:
                self.status.emit("Connecting to the Pluto...")
                source = open_radio()
                self.loop(source)
            except (Exception, SystemExit) as exc:
                self.status.emit(f"Stopped: {exc}")
            finally:
                if source is not None:
                    source.close()

        def loop(self, source):
            target = freq or last
            if tunable and not stations:
                commands.put(("scan", None))
            elif tunable:
                commands.put(("tune", target or next(iter(stations))))
            rx, dec, psd, current = Receiver(), Decoder(), None, target
            while not self.isInterruptionRequested():
                action = value = None
                while not commands.empty():        # only the newest counts
                    action, value = commands.get()
                if action == "scan":
                    best = self.scan(source)
                    # A click during the scan is already in the queue.
                    if commands.empty():
                        commands.put(("tune", current or best or 100e6))
                    continue
                if action == "tune":
                    source.tune(value)
                    current = value
                    rx, dec, psd = Receiver(), Decoder(), None
                    self.tuned.emit(value)
                iq = source.read()
                if iq is None:
                    self.status.emit("End of the recording")
                    return
                rx.mono = self.mono
                out = rx(iq)
                dec.feed(out.bits, out.reliability)
                if player:
                    player.write(out.audio)
                f, p = welch(out.mpx, FS_MPX, nperseg=2048)
                psd = p if psd is None else 0.8 * psd + 0.2 * p
                self.result.emit((f, psd, out, dec, current))

        def scan(self, source):
            """Find stations with a stereo pilot. Return the strongest."""
            self.scanning.emit(True)
            best = None
            try:
                self.status.emit("Scanning 87.5 to 108 MHz...")
                candidates = [f for f, _ in source.survey()]
                for i, f in enumerate(candidates):
                    if self.isInterruptionRequested() or not commands.empty():
                        break
                    self.status.emit(f"Checking {f / 1e6:.1f} MHz "
                                     f"({i + 1} of {len(candidates)})")
                    source.tune(f)
                    if identify(source, 1.0, need_name=False)[1]:
                        best = best or f
                        self.found.emit(f)
                if best is None:
                    best = next((f for f in candidates
                                 if not is_clock_spur(f)), None)
            except SystemExit as exc:              # no signal at all
                self.status.emit(str(exc))
            self.scanning.emit(False)
            return best

    pg.setConfigOptions(antialias=True, background="#14171c",
                        foreground="#c9d1d9")
    app = pg.mkQApp("FM radio")
    win = QtWidgets.QWidget()
    win.setWindowTitle("Pluto+ FM radio")
    win.setStyleSheet(STYLE)
    win.resize(1180, 680)
    page = QtWidgets.QHBoxLayout(win)

    # Left: controls
    side = QtWidgets.QVBoxLayout()
    page.addLayout(side)
    dial = QtWidgets.QDoubleSpinBox()
    dial.setRange(87.5, 108.0)
    dial.setSingleStep(0.1)
    dial.setDecimals(1)
    dial.setSuffix(" MHz")
    dial.setKeyboardTracking(False)
    dial.setValue((freq or last or 100e6) / 1e6)
    side.addWidget(dial)
    row = QtWidgets.QHBoxLayout()
    previous = QtWidgets.QPushButton("< Previous")
    following = QtWidgets.QPushButton("Next >")
    row.addWidget(previous)
    row.addWidget(following)
    side.addLayout(row)
    side.addWidget(QtWidgets.QLabel("Stations (click to listen)"))
    box = QtWidgets.QListWidget()
    side.addWidget(box, 1)
    scan_button = QtWidgets.QPushButton("Scan for stations")
    side.addWidget(scan_button)
    mono = QtWidgets.QCheckBox("Mono (less noise on weak stations)")
    side.addWidget(mono)
    side.addWidget(QtWidgets.QLabel("Volume"))
    volume = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
    volume.setRange(0, 100)
    volume.setValue(round(100 * player.volume) if player else 0)
    volume.setEnabled(player is not None)
    side.addWidget(volume)
    for i in range(side.count()):
        if side.itemAt(i).widget():
            side.itemAt(i).widget().setFixedWidth(290)

    # Right: station text and plots
    main = QtWidgets.QVBoxLayout()
    page.addLayout(main, 1)
    name = QtWidgets.QLabel(" ")
    name.setStyleSheet("font-size: 42px; font-weight: bold;")
    text = QtWidgets.QLabel(" ")
    text.setWordWrap(True)
    text.setMinimumHeight(48)
    text.setStyleSheet("font-size: 18px;")
    info = QtWidgets.QLabel(" ")
    info.setStyleSheet("color: #9aa4af;")
    for widget in (name, text, info):
        main.addWidget(widget)
    plots = QtWidgets.QHBoxLayout()
    main.addLayout(plots, 1)
    spec = pg.PlotWidget(title="FM multiplex spectrum")
    spec.setLabel("bottom", "Frequency (kHz)")
    spec.setLabel("left", "Level (dB)")
    spec.setXRange(0, 75, padding=0.01)
    spec.setYRange(-110, -25)
    for lo, hi, label, colour in BANDS:
        fill = pg.mkColor(colour)
        fill.setAlpha(45)
        spec.addItem(pg.LinearRegionItem((lo, hi), movable=False, brush=fill,
                                         pen=pg.mkPen(None)))
        tag = pg.TextItem(label, color=colour, anchor=(0.5, 0))
        tag.setPos((lo + hi) / 2, -25)
        spec.addItem(tag)
    curve = spec.plot(pen=pg.mkPen("#e6edf3", width=1.3))
    plots.addWidget(spec, 3)
    const = pg.PlotWidget(title="RDS symbols")
    const.setAspectLocked(True)
    const.setXRange(-2, 2)
    const.setYRange(-2, 2)
    dots = pg.ScatterPlotItem(size=6, brush=pg.mkBrush(232, 104, 90, 150),
                              pen=None)
    const.addItem(dots)
    plots.addWidget(const, 1)

    worker = Worker()
    trail = []
    frames = []
    state = {"freq": None, "busy": False}

    def refill():
        box.blockSignals(True)
        box.clear()
        for f in sorted(stations):
            item = QtWidgets.QListWidgetItem(
                f"{f / 1e6:5.1f}   {stations[f]}".rstrip())
            item.setData(QtCore.Qt.ItemDataRole.UserRole, f)
            box.addItem(item)
            if state["freq"] and abs(f - state["freq"]) < 1e3:
                box.setCurrentItem(item)
        box.blockSignals(False)

    def tune(f):
        if tunable:
            commands.put(("tune", round(f / 1e5) * 1e5))

    def step(direction):
        now = state["freq"] or dial.value() * 1e6
        known = sorted(stations)
        ahead = [f for f in known if (f - now) * direction > 1e3]
        if ahead:
            tune(min(ahead, key=lambda f: abs(f - now)))
        elif known:
            tune(known[0] if direction > 0 else known[-1])
        else:
            tune(min(108e6, max(87.5e6, now + direction * 1e5)))

    def on_tuned(f):
        state["freq"] = f
        dial.blockSignals(True)
        dial.setValue(f / 1e6)
        dial.blockSignals(False)
        trail.clear()
        frames.clear()
        dots.clear()
        name.setText(stations.get(f) or f"{f / 1e6:.1f} MHz")
        text.setText(" ")
        refill()

    def on_found(f):
        stations.setdefault(f, "")
        refill()

    def on_scanning(busy):
        state["busy"] = busy
        scan_button.setEnabled(not busy)
        scan_button.setText("Scanning..." if busy else "Scan for stations")

    def start_scan():
        stations.clear()
        refill()
        commands.put(("scan", None))

    def update(result):
        f, psd, out, dec, freq_now = result
        curve.setData(f / 1e3, 10 * np.log10(psd + 1e-20))
        trail.append(out.symbols)
        del trail[:-4]
        s = np.concatenate(trail)
        if len(s):
            s = s / (np.sqrt(np.mean(np.abs(s)**2)) + 1e-20)
            dots.setData(s.real, s.imag)
        if dec.ps.strip():
            name.setText(dec.ps)
            if freq_now and dec.ps.strip() not in frames:
                # Some stations scroll several texts through the name field.
                frames.append(dec.ps.strip())
                if len(frames) <= 4:
                    stations[freq_now] = " ".join(frames)
                    refill()
        text.setText(dec.rt or " ")
        parts = [f"{freq_now / 1e6:.1f} MHz" if freq_now else "Recording",
                 ("STEREO" if out.stereo and not mono.isChecked()
                  else "MONO"), f"pilot {100 * out.pilot:.1f} %"]
        if dec.pi is not None:
            parts.append(f"PI {dec.pi:04X}")
            if dec.pty:
                parts.append(PTY[dec.pty])
        parts.append(f"RDS errors {100 * dec.block_error_rate:.0f} %"
                     if dec.synced and dec.recent else "no RDS yet")
        if dec.clock:
            parts.append(dec.clock.strftime("%d %b %Y %H:%M"))
        info.setText("   |   ".join(parts))

    def set_volume(v):
        if player:
            player.volume = v / 100

    worker.result.connect(update)
    worker.status.connect(lambda m: info.setText(m))
    worker.tuned.connect(on_tuned)
    worker.found.connect(on_found)
    worker.scanning.connect(on_scanning)
    box.itemClicked.connect(
        lambda item: tune(item.data(QtCore.Qt.ItemDataRole.UserRole)))
    dial.valueChanged.connect(lambda v: tune(v * 1e6))
    previous.clicked.connect(lambda: step(-1))
    following.clicked.connect(lambda: step(1))
    scan_button.clicked.connect(start_scan)
    mono.toggled.connect(lambda on: setattr(worker, "mono", on))
    volume.valueChanged.connect(set_volume)
    for widget in (dial, previous, following, box, scan_button):
        widget.setEnabled(tunable)
    refill()
    win.show()
    worker.start()

    def finish():
        if screenshot:
            win.grab().save(screenshot)
        win.close()
        app.quit()

    if quit_after:
        QtCore.QTimer.singleShot(int(quit_after * 1000), finish)
    if on_ready:
        on_ready(dict(box=box, dial=dial, next=following, name=name,
                      info=info, state=state, scan=scan_button, tune=tune,
                      stations=stations, finish=finish))
    app.exec()
    worker.requestInterruption()
    worker.wait(8000)
    if player:
        player.close()
    if remember and stations:
        device.save_log("stations", {
            "stations": {str(f): n for f, n in stations.items()},
            "last": state["freq"]})
    return stations
