"""Command line: gui, listen, scan, capture."""

import argparse
import time
import traceback

import numpy as np

from .audio import Player, WavWriter
from .device import FULL_SCALE, LOG_DIR, save_log
from .dsp import FS_IQ, Receiver
from .rds import PTY, Decoder
from .sources import BLOCK, FileSource, PlutoSource, SimBand, SimSource


def open_source(args, realtime):
    if args.sim:
        return SimSource(loop=True, realtime=realtime), "Simulated station"
    if args.file:
        src = FileSource(args.file, realtime)
        return src, f"{src.freq / 1e6:.1f} MHz (recording)"
    if args.freq is not None and not 70 <= args.freq <= 110:
        raise SystemExit("frequency must be in MHz, for example 99.2")
    src = PlutoSource(args.uri, args.gain, port_index(args))
    if args.freq is None:
        args.freq = src.tune_best() / 1e6
    else:
        src.tune(args.freq * 1e6)
    return src, f"{args.freq:.1f} MHz"


def port_index(args):
    return args.port - 1


def cmd_gui(args):
    from .gui import run
    player = None
    if not args.mute:
        try:
            player = Player(args.volume)
        except (Exception, SystemExit) as exc:
            print(f"No sound: {exc}")
    if args.file:
        def radio():
            return FileSource(args.file, realtime=True)
    elif args.sim:
        radio = SimBand
    else:
        def radio():
            return PlutoSource(args.uri, args.gain, port_index(args))
    run(radio, player, args.freq and args.freq * 1e6,
        tunable=not args.file, remember=not (args.sim or args.file),
        quit_after=args.seconds, screenshot=args.screenshot)


def cmd_listen(args):
    player = None if args.mute else Player(args.volume)
    wav = WavWriter(args.wav) if args.wav else None
    src, title = open_source(args, not args.mute)
    rx, dec = Receiver(), Decoder()
    print(title, "- press Ctrl+C to stop")
    shown = None
    blocks = 0
    try:
        while args.seconds is None or blocks < args.seconds * 10:
            iq = src.read()
            if iq is None:
                break
            blocks += 1
            out = rx(iq)
            dec.feed(out.bits, out.reliability)
            for sink in (player, wav):
                if sink:
                    sink.write(out.audio)
            state = (out.stereo, dec.pi, dec.ps, dec.rt)
            if state != shown:
                shown = state
                pi = "----" if dec.pi is None else f"{dec.pi:04X}"
                pty = "" if dec.pty is None else PTY[dec.pty]
                print(f"[{blocks / 10:6.1f} s] "
                      f"{'stereo' if out.stereo else 'mono  '} PI {pi} "
                      f"| {dec.ps:8} | {pty} | {dec.rt}")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        for sink in (player, wav):
            if sink:
                sink.close()
    if dec.block_error_rate is not None:
        print(f"RDS: {dec.groups} groups, recent block error rate "
              f"{100 * dec.block_error_rate:.1f} %")


def cmd_scan(args):
    from .scan import identify, is_clock_spur
    src = PlutoSource(args.uri, args.gain, port_index(args))
    rows = []
    try:
        stations = src.survey()
        print(f"Checking {len(stations)} candidates, strongest first\n")
        print("  MHz    dB  mode    PI    name      type")
        for freq, level in stations:
            src.tune(freq)
            dec, stereo, report = identify(src, args.seconds or 12)
            if not stereo and (level < 15 or is_clock_spur(freq) or any(
                    abs(f - freq) < 2e6 and v > level + 35
                    for f, v in stations)):
                continue        # weak, clock leakage, or a sideband
            pi = "----" if dec.pi is None else f"{dec.pi:04X}"
            pty = "" if dec.pty is None else PTY[dec.pty]
            rows.append(dict(mhz=freq / 1e6, level=level, stereo=stereo,
                             pi=pi, name=dec.ps, type=pty,
                             block_errors=dec.block_error_rate, **report))
            print(f"{freq / 1e6:6.1f} {level:4.0f}  "
                  f"{'stereo' if stereo else 'mono  '}  {pi}  "
                  f"{dec.ps:8}  {pty}", flush=True)
        weak = [r for r in rows if r["stereo"] and not r["name"].strip()]
        if weak and len(weak) == sum(r["stereo"] for r in rows):
            print("\nNo names decoded. Recording 8 s of "
                  f"{weak[0]['mhz']:.1f} MHz to logs/debug.npz ...")
            src.tune(weak[0]["mhz"] * 1e6)
            LOG_DIR.mkdir(exist_ok=True)
            record(src, 8, LOG_DIR / "debug.npz", src.freq)
        slow = [r for r in rows if r["seconds"] > 1
                and r["elapsed"] > 1.1 * r["seconds"]]
        if slow:
            print("Warning: samples were dropped, so RDS cannot decode. "
                  "Close other programs.")
    finally:
        src.close()
        save_log("last_scan", {"stations": rows})
    named = sum(bool(r["name"].strip()) for r in rows)
    print(f"\n{len(rows)} stations, {named} with an RDS name")
    if not any(r["stereo"] for r in rows):
        print("No stereo pilot found, so reception is poor. Extend the antenna "
              "fully and\nmove it to a window, away from the laptop and its "
              "charger.")


def record(src, seconds, path, freq):
    """Save raw IQ. Return (seconds of signal, elapsed time, peak)."""
    count = round(seconds * 10)
    out = np.zeros((count * BLOCK, 2), np.int16)
    start = time.monotonic()
    for i in range(count):
        iq = src.read()
        if iq is None:
            raise SystemExit("the source ended early")
        part = out[i * BLOCK:(i + 1) * BLOCK]
        part[:, 0] = np.round(iq.real * FULL_SCALE)
        part[:, 1] = np.round(iq.imag * FULL_SCALE)
    elapsed = time.monotonic() - start
    np.savez(path, iq=out, freq=freq, fs=FS_IQ, elapsed=elapsed)
    return count / 10, elapsed, np.abs(out).max() / FULL_SCALE


def cmd_capture(args):
    src, title = open_source(args, False)
    seconds, elapsed, top = record(src, args.seconds or 10, args.out,
                                   (args.freq or 0) * 1e6)
    src.close()
    print(f"{title}: saved {seconds:.1f} s to {args.out}, "
          f"peak {top:.2f} of full scale")
    if elapsed > 1.1 * seconds and not (args.sim or args.file):
        print("warning: samples were dropped during the capture")


def main(argv=None):
    p = argparse.ArgumentParser(prog="fmrds", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    radio = argparse.ArgumentParser(add_help=False)
    radio.add_argument("--uri", default="auto")
    radio.add_argument("--gain", type=int, help="dB; default is automatic")
    radio.add_argument("--port", type=int, choices=(1, 2), default=1,
                       help="RX port with the antenna; default is 1")
    radio.add_argument("--seconds", type=float)
    tuned = argparse.ArgumentParser(add_help=False)
    tuned.add_argument("freq", type=float, nargs="?", help="MHz; default is the strongest station")
    tuned.add_argument("--sim", action="store_true", help="no hardware")
    tuned.add_argument("--file", help="replay a capture")
    sound = argparse.ArgumentParser(add_help=False)
    sound.add_argument("--mute", action="store_true")
    sound.add_argument("--volume", type=float, default=0.7)

    g = sub.add_parser("gui", parents=[tuned, radio, sound], help="radio window")
    g.add_argument("--screenshot", help="save the window (needs --seconds)")
    g.set_defaults(fn=cmd_gui)
    li = sub.add_parser("listen", parents=[tuned, radio, sound],
                        help="terminal receiver")
    li.add_argument("--wav", help="also write a WAV file")
    li.set_defaults(fn=cmd_listen)
    sub.add_parser("scan", parents=[radio],
                   help="list stations").set_defaults(fn=cmd_scan)
    c = sub.add_parser("capture", parents=[tuned, radio], help="save raw IQ")
    c.add_argument("--out", default="capture.npz")
    c.set_defaults(fn=cmd_capture)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except Exception:
        save_log("last_error", {"command": args.command,
                                "error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
