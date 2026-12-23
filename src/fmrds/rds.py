"""RDS block synchronisation, group decoding, and a small encoder for tests.

Based on IEC 62106: 26-bit blocks (16 data + 10 check), four blocks per group.
"""

from collections import deque
from datetime import datetime, timedelta, timezone
from itertools import combinations

POLY = 0x5B9
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
POSITION = {"A": 0, "B": 1, "C": 2, "C'": 2, "D": 3}
NAME = {v: k for k, v in OFFSETS.items()}

PTY = ["None", "News", "Current affairs", "Information", "Sport", "Education",
       "Drama", "Culture", "Science", "Varied", "Pop music", "Rock music",
       "Easy listening", "Light classical", "Serious classical",
       "Other music", "Weather", "Finance", "Children", "Social affairs",
       "Religion", "Phone-in", "Travel", "Leisure", "Jazz", "Country",
       "National music", "Oldies", "Folk music", "Documentary",
       "Alarm test", "Alarm"]

_HIGH = ("áàéèíìóòúùÑÇŞβ¡Ĳ" "âäêëîïôöûüñçşǧıĳ" "ªα©‰Ǧěňőπ€£$←↑→↓"
         "º¹²³±İńűµ¿÷°¼½¾§" "ÁÀÉÈÍÌÓÒÚÙŘČŠŽÐĿ" "ÂÄÊËÎÏÔÖÛÜřčšžđŀ"
         "ÃÅÆŒŷÝÕØÞŊŔĆŚŹŦð" "ãåæœŵýõøþŋŕćśźŧ ")


def char(code):
    if 0x20 <= code < 0x7F:
        return chr(code)
    return _HIGH[code - 0x80] if code >= 0x80 else " "


def checkword(data):
    """Remainder of data * x^10 divided by the generator polynomial."""
    reg = data << 10
    for bit in range(25, 9, -1):
        if reg >> bit & 1:
            reg ^= POLY << (bit - 10)
    return reg


def offset_name(word):
    """Name of the offset word that makes this 26-bit word valid, or None."""
    return NAME.get(checkword(word >> 10) ^ (word & 0x3FF))


def repair(word, reliability, wanted):
    """Fix a damaged block with soft information.

    One wrong symbol flips two neighbouring bits, because the bits are
    differentially coded. Try one or two of the six least reliable symbols.
    reliability holds 27 values: the symbol before the block, then its 26.
    """
    weak = sorted(range(27), key=reliability.__getitem__)[:6]
    trials = [c for n in (1, 2) for c in combinations(weak, n)]
    trials.sort(key=lambda c: sum(reliability[i] for i in c))
    for trial in trials:
        fixed = word
        for i in trial:
            fixed ^= (3 << (26 - i) >> 1) & 0x3FFFFFF
        name = offset_name(fixed)
        if name in wanted:
            return fixed, name
    return word, None


WANTED = [("A",), ("B",), ("C", "C'"), ("D",)]


class Decoder:
    """Feed bits; read the station fields.

    A repaired block is wrong about 2 % of the time, so its content only
    counts when the same value arrives twice.
    """

    def __init__(self):
        self.reg = 0
        self.count = 0
        self.synced = False
        self.seen = deque(maxlen=12)         # (bit index, position)
        self.recent = deque(maxlen=80)       # True = good block
        self.blocks = [None] * 4
        self.clean = [False] * 4
        self.soft = deque([1.0] * 27, maxlen=27)
        self.pending = {}
        self.c_prime = False
        self.groups = 0
        self.pi = None
        self.pty = None
        self.tp = self.ta = self.music = None
        self._ps = [None] * 4
        self.ps = ""
        self._rt = [None] * 16
        self._rt_flag = None
        self.rt = ""
        self.clock = None

    @property
    def block_error_rate(self):
        """Share of bad blocks over the last 80, or None before sync."""
        if not self.recent:
            return None
        return 1 - sum(self.recent) / len(self.recent)

    def feed(self, bits, reliability=None):
        if reliability is None:
            reliability = [1.0] * len(bits)
        for b, r in zip(bits, reliability):
            self.soft.append(float(r))
            self.reg = (self.reg << 1 | int(b)) & 0x3FFFFFF
            self.count += 1
            if self.synced:
                self.left -= 1
                if self.left == 0:
                    self.left = 26
                    self._block(self.reg)
            else:
                self._search()

    def _search(self):
        """Lock after three valid blocks with the right spacing and order."""
        name = offset_name(self.reg)
        if name is None:
            return
        pos = POSITION[name]
        hits = 1
        for count, p in self.seen:
            gap = self.count - count
            if gap % 26 == 0 and gap <= 26 * 8 and \
                    (p + gap // 26) % 4 == pos:
                hits += 1
        self.seen.append((self.count, pos))
        if hits >= 3:
            self.synced = True
            self.left = 26
            self.pos = pos
            self.blocks = [None] * 4
            self.recent.clear()
            self._store(name, self.reg, True)

    def _block(self, word):
        self.pos = (self.pos + 1) % 4
        name = offset_name(word)
        clean = name in WANTED[self.pos]
        if not clean:
            word, name = repair(word, self.soft, WANTED[self.pos])
        self._store(name, word, clean)
        if len(self.recent) >= 20 and sum(list(self.recent)[-20:]) < 4:
            self.synced = False
            self.seen.clear()

    def _store(self, name, word, clean):
        self.recent.append(name is not None)
        if self.pos == 0:
            self.blocks = [None] * 4
        self.blocks[self.pos] = None if name is None else word >> 10
        self.clean[self.pos] = clean
        if self.pos == 2:
            self.c_prime = name == "C'"
        if self.pos == 3:
            self._group()

    def _sure(self, key, value, clean):
        """Accept a clean value, or any value seen twice in a row."""
        again = self.pending.get(key) == value
        self.pending[key] = value
        return clean or again

    def _group(self):
        a, b, c, d = self.blocks
        if a is not None and self._sure("pi", a, False):
            self.pi = a
        if b is None:
            return
        self.groups += 1
        kind, version_b = b >> 12, bool(b >> 11 & 1)
        if self._sure("pty", b >> 5 & 63, False):
            self.tp = bool(b >> 10 & 1)
            self.pty = b >> 5 & 31
        clean_bd = self.clean[1] and self.clean[3]
        if kind == 0 and d is not None:
            seg = b & 3
            text = char(d >> 8) + char(d & 255)
            if self._sure(("ps", seg), text, clean_bd):
                self.ta = bool(b >> 4 & 1)
                self.music = bool(b >> 3 & 1)
                if self._ps[seg] not in (None, text):
                    self._ps = [None] * 4     # the station changed its text
                self._ps[seg] = text
                if None not in self._ps:
                    self.ps = "".join(self._ps)
        elif kind == 2:
            self._radiotext(b, c, d, version_b)
        elif kind == 4 and not version_b and None not in (c, d) \
                and clean_bd and self.clean[2]:
            self._time(b, c, d)

    def _radiotext(self, b, c, d, version_b):
        words = [d] if version_b else [c, d]
        clean = self.clean[1] and self.clean[3] and \
            (version_b or self.clean[2])
        if None in words or not self._sure(("rt", b & 31), words, clean):
            return
        flag = b >> 4 & 1
        if flag != self._rt_flag:             # flag toggles on new text
            self._rt_flag = flag
            self._rt = [None] * 16
        codes = [x for w in words for x in (w >> 8, w & 255)]
        self._rt[b & 15] = codes
        text = ""
        for seg in self._rt:
            if seg is None:
                return                        # wait for missing segments
            for code in seg:
                if code == 0x0D:
                    self.rt = text.rstrip()
                    return
                text += char(code)
        self.rt = text.rstrip()

    def _time(self, b, c, d):
        mjd = (b & 3) << 15 | c >> 1
        hour = (c & 1) << 4 | d >> 12
        minute = d >> 6 & 63
        if hour > 23 or minute > 59 or mjd < 50000:
            return
        half_hours = (d & 31) * (-1 if d >> 5 & 1 else 1)
        utc = datetime(1858, 11, 17, hour, minute,
                       tzinfo=timezone.utc) + timedelta(days=mjd)
        self.clock = utc.astimezone(timezone(timedelta(minutes=30 * half_hours)))


def encode_group(a, b, c, d):
    """Four 16-bit words -> 104 bits. Version B groups are not supported."""
    bits = []
    for word, name in zip((a, b, c, d), "ABCD"):
        full = word << 10 | checkword(word) ^ OFFSETS[name]
        bits += [full >> i & 1 for i in range(25, -1, -1)]
    return bits


def encode_station(pi, ps, rt, pty=10):
    """One full cycle of 0A and 2A groups for a station."""
    ps = ps.ljust(8)[:8].encode("ascii")
    rt = rt[:63].encode("ascii") + b"\r"
    rt += b" " * (-len(rt) % 4)
    base = pty << 5
    names = [encode_group(pi, base | 0x08 | i, 0xE0CD,
                          ps[2 * i] << 8 | ps[2 * i + 1]) for i in range(4)]
    texts = [encode_group(pi, 0x2000 | base | i // 4,
                          rt[i] << 8 | rt[i + 1], rt[i + 2] << 8 | rt[i + 3])
             for i in range(0, len(rt), 4)]
    bits = []
    for i in range(max(4, len(texts)) * 4):
        bits += names[i % 4] + texts[i % len(texts)]
    return bits
