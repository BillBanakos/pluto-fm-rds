"""Audio output: WAV file and sound card."""

import threading
import wave

import numpy as np

from .dsp import FS_AUDIO


def to_int16(audio):
    return (np.clip(audio, -1, 1) * 32767).astype("<i2")


class WavWriter:
    def __init__(self, path):
        self.f = wave.open(str(path), "wb")
        self.f.setnchannels(2)
        self.f.setsampwidth(2)
        self.f.setframerate(FS_AUDIO)

    def write(self, audio):
        self.f.writeframes(to_int16(audio).tobytes())

    def close(self):
        self.f.close()


class Player:
    """Sound card output with a short buffer.

    The SDR and the sound card have different clocks, so the buffer slowly
    fills or drains. It drops old audio above 1 s and refills after a gap.
    """

    def __init__(self, volume=0.7):
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise SystemExit(
                "sounddevice is missing: pip install -e .[audio]") from exc
        self.volume = volume
        self.buffer = np.zeros((0, 2), np.float32)
        self.lock = threading.Lock()
        self.ready = False
        self.stream = sd.OutputStream(samplerate=FS_AUDIO, channels=2,
                                      dtype="float32", callback=self._fill)
        self.stream.start()

    def write(self, audio):
        with self.lock:
            self.buffer = np.concatenate(
                [self.buffer, audio.astype(np.float32)])
            if len(self.buffer) > FS_AUDIO:
                self.buffer = self.buffer[-FS_AUDIO // 2:]
            if len(self.buffer) > 0.3 * FS_AUDIO:
                self.ready = True

    def _fill(self, out, frames, _time, _status):
        with self.lock:
            if not self.ready or len(self.buffer) < frames:
                self.ready = False
                out[:] = 0
                return
            out[:] = np.clip(self.buffer[:frames] * self.volume, -1, 1)
            self.buffer = self.buffer[frames:]

    def close(self):
        self.stream.stop()
        self.stream.close()
