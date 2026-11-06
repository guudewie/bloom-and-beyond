# EVOLVE-BLOCK-START
import math
import struct
import zlib

import numpy as np

PARTITIONS = 6926
BUDGET_BYTES = 6_250

LENGTHS = (4, 5, 6, 8, 10, 13, 16)
COVERAGE = {4: 1.0, 5: 1.0, 6: 1.0, 8: 0.8, 10: 0.8, 13: 0.55, 16: 0.55}
STRIDE = 2
LOW_DF = 0.01
LONG_DF_MAX = 0.60
MIN_NOVELTY = 0.25
FEATURE_CAP = 250_000
COUNT_BITS = 25
PRE_BITS = 24
STAT_SAMPLES = 96

# Gram classes: 0 = 4-gram outside the dictionary, 1-8 = dictionary 4-grams by df, 9-13 = longer grams.
FIRST_BOUNDS = np.array([0.03, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90])
LONG_BOUNDS = np.array([0.03, 0.10, 0.20, 0.50])
NUM_CLASSES = 14
DF_MID = np.array([0.003, 0.02, 0.06, 0.15, 0.27, 0.42, 0.60, 0.80, 0.95,
                   0.02, 0.06, 0.15, 0.33, 0.55])
WEIGHTS = np.array([4.0, 1.6, 1.4, 1.0, 1.2, 1.0, 0.6, 0.2, 0.0,
                    0.9, 0.8, 0.6, 0.5, 0.2])

KMAX = 6            # most equations a gram may receive
LEVELS = 128        # per-partition water levels
LEVEL_STEP = 8      # one level lowers every class by 8/256 equations
FLAG_ALL_PASS = 255
LOAD = 0.93         # equations per ribbon slot
WIDTH = 64
OV_CAP = 40         # failed equations stored as 16-bit tags
HEADER_BYTES = 2
MAX_TESTS = 32

BLOB_HEAD = "<I%dh" % NUM_CLASSES
BLOB_HEAD_SIZE = struct.calcsize(BLOB_HEAD)

MASK64 = (1 << 64) - 1
SECOND = np.uint64(0xC2B2AE3D27D4EB4F)
FINAL = np.uint64(0xFF51AFD7ED558CCD)
SHIFT32 = np.uint64(32)
MULTIPLIERS = {L: np.uint64((0x9E3779B97F4A7C15 + L * 0x2545F4914F6CDD1E) & MASK64) for L in LENGTHS}
WIDTH_MASKS = {L: np.uint64((1 << (8 * L)) - 1) for L in LENGTHS if L < 8}
JSEEDS = [np.uint64((0x243F6A8885A308D3 + j * 0x13198A2E03707344) & MASK64) for j in range(KMAX)]
ROW_M1 = np.uint64(0xBF58476D1CE4E5B9)
ROW_M2 = np.uint64(0x94D049BB133111EB)
ROW_M3 = np.uint64(0xD6E8FEB86659FD93)
EMPTY = np.zeros(0, dtype=np.int64)
EMPTY_U = np.zeros(0, dtype=np.uint64)

try:
    _popcount = int.bit_count
except AttributeError:
    def _popcount(x):
        return bin(x).count("1")


# ----- gram hashing: the one code path shared by train, build and queries -----
def _code8(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    n = len(buf)
    padded = np.concatenate((buf, np.zeros(7, dtype=np.uint8)))
    codes = np.zeros(n, dtype=np.uint64)
    for j in range(8):
        codes |= padded[j:j + n].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _hash(c8: np.ndarray, n: int, length: int) -> np.ndarray:
    windows = n - length + 1
    if length < 8:
        h = (c8[:windows] & WIDTH_MASKS[length]) * MULTIPLIERS[length]
    elif length == 8:
        h = c8[:windows] * MULTIPLIERS[length]
    else:
        tail = length - 8
        h = c8[:windows] * MULTIPLIERS[length] + c8[tail:tail + windows] * SECOND
    h = h ^ (h >> SHIFT32)
    return h * FINAL


def _make_pre(keys: np.ndarray) -> np.ndarray:
    pre = np.zeros(1 << PRE_BITS, dtype=bool)
    if keys.size:
        pre[(keys >> np.uint64(32 - PRE_BITS)).astype(np.int64)] = True
    return pre


def _match(fp: np.ndarray, keys: np.ndarray, pre: np.ndarray):
    """Windows whose fingerprint is in the dictionary, and their dictionary ranks."""
    if keys.size == 0 or fp.size == 0:
        return EMPTY, EMPTY
    candidates = np.flatnonzero(pre[(fp >> np.uint64(32 - PRE_BITS)).astype(np.int64)])
    if candidates.size == 0:
        return EMPTY, EMPTY
    wanted = fp[candidates]
    ranks = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
    hit = keys[ranks] == wanted
    return candidates[hit], ranks[hit]


def _features(data: bytes, keys, vals, pre):
    """The distinct recordable grams of the data, as (hash, class)."""
    n = len(data)
    if n < LENGTHS[0]:
        return EMPTY_U, EMPTY
    c8 = _code8(data)
    hashes = []
    classes = []
    for length in LENGTHS:
        if n < length:
            break
        h = _hash(c8, n, length)
        where, ranks = _match(h >> SHIFT32, keys, pre)
        if length == LENGTHS[0]:
            cls = np.zeros(h.size, dtype=np.uint8)
            if where.size:
                cls[where] = vals[ranks]
            hashes.append(h)
            classes.append(cls)
        elif where.size:
            hashes.append(h[where])
            classes.append(vals[ranks])
    merged = np.concatenate(hashes)
    merged_classes = np.concatenate(classes)
    unique, first = np.unique(merged, return_index=True)
    return unique, merged_classes[first].astype(np.int64)


def _rows(h: np.ndarray, c: np.ndarray, k: np.ndarray, m: int):
    """The equations of the grams under per-class equation counts k (in 1/256 units)."""
    if h.size == 0:
        return EMPTY_U, EMPTY_U, EMPTY_U, EMPTY_U, EMPTY, EMPTY
    u = ((h >> np.uint64(16)) & np.uint64(255)).astype(np.int64)
    counts = (k[c] + u) >> 8
    span = np.uint64(m - WIDTH + 1)
    out = ([], [], [], [], [], [])
    for j in range(KMAX):
        sel = np.flatnonzero(counts > j)
        if sel.size == 0:
            break
        x = (h[sel] ^ JSEEDS[j]) * ROW_M1
        x = x ^ (x >> np.uint64(29))
        x = x * ROW_M2
        x = x ^ (x >> SHIFT32)
        starts = ((x >> SHIFT32) * span) >> SHIFT32
        coefs = x * ROW_M3
        coefs = (coefs ^ (coefs >> np.uint64(31))) | np.uint64(1)
        rhs = (x >> np.uint64(3)) & np.uint64(1)
        tags = (x >> np.uint64(8)) & np.uint64(0xFFFF)
        out[0].append(starts)
        out[1].append(coefs)
        out[2].append(rhs)
        out[3].append(tags)
        out[4].append(c[sel])
        out[5].append(256 * (j + 1) - u[sel])
    if not out[0]:
        return EMPTY_U, EMPTY_U, EMPTY_U, EMPTY_U, EMPTY, EMPTY
    return tuple(np.concatenate(part) for part in out)


# ----- tables decoded from the shared summary -----
def _usable_bytes(shared_length: int) -> int:
    return BUDGET_BYTES - math.ceil(shared_length / PARTITIONS)


def _slots_for(shared_length: int) -> int:
    return (_usable_bytes(shared_length) - HEADER_BYTES - 2 * OV_CAP) * 8


class _Tables:
    __slots__ = ("keys", "vals", "pre", "kint", "klist", "active", "full", "m", "size", "z_off", "plans")

    def __init__(self, keys, vals, base, shared_length):
        self.keys = keys
        self.vals = vals
        self.pre = _make_pre(keys)
        levels = np.arange(LEVELS, dtype=np.int64).reshape(-1, 1) * LEVEL_STEP
        self.kint = np.clip(base.astype(np.int64).reshape(1, -1) - levels, 0, KMAX * 256)
        self.klist = self.kint.tolist()
        self.active = self.kint[0] > 0
        self.full = np.full(NUM_CLASSES, KMAX * 256, dtype=np.int64)
        self.size = _usable_bytes(shared_length)
        self.m = _slots_for(shared_length)
        self.z_off = HEADER_BYTES + 2 * OV_CAP
        self.plans = {}


_TABLES = {}


def _decode_shared(shared: bytes) -> _Tables:
    if not shared:
        base = np.zeros(NUM_CLASSES, dtype=np.int64)
        base[0] = 256 + (LEVELS // 2) * LEVEL_STEP
        return _Tables(np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint8), base, 0)
    head = struct.unpack_from(BLOB_HEAD, shared, 0)
    count = head[0]
    base = np.array(head[1:], dtype=np.int64)
    raw = zlib.decompress(shared[BLOB_HEAD_SIZE:])
    deltas = np.frombuffer(raw, dtype="<u4", count=count, offset=0)
    vals = np.frombuffer(raw, dtype=np.uint8, count=count, offset=4 * count)
    keys = np.cumsum(deltas.astype(np.uint64), dtype=np.uint64)
    return _Tables(keys, vals, base, len(shared))


def _tables(shared: bytes) -> _Tables:
    tables = _TABLES.get(shared)
    if tables is None:
        tables = _decode_shared(shared)
        _TABLES[shared] = tables
    return tables


# ----- training: Apriori count stages, then class statistics -----
class _Trainer:
    def __init__(self):
        self.stage = 0
        planned = max(1, (PARTITIONS // (len(LENGTHS) + 1)) // STRIDE)
        self.threshold = max(2, math.ceil(LOW_DF * planned))
        self.counts = np.zeros(1 << COUNT_BITS, dtype=np.uint16)
        self.previous = None
        self.previous_seen = 1
        self.seen = 0
        self.events = []
        self.candidates = []
        self.keys = None
        self.vals = None
        self.pre = None
        self.class_rows = np.zeros(NUM_CLASSES, dtype=np.float64)
        self.stat_seen = 0

    def count(self, text: bytes):
        length = LENGTHS[self.stage]
        n = len(text)
        if n < length:
            return
        self.seen += 1
        c8 = _code8(text)
        h = _hash(c8, n, length)
        parent_a = parent_b = None
        if self.stage > 0:
            shorter = LENGTHS[self.stage - 1]
            gap = length - shorter
            windows = n - length + 1
            short_slots = (_hash(c8, n, shorter) >> np.uint64(64 - COUNT_BITS)).astype(np.int64)
            frequent = self.previous[short_slots] >= self.threshold
            keep = frequent[:windows] & frequent[gap:gap + windows]
            h = h[keep]
            parent_a = short_slots[:windows][keep]
            parent_b = short_slots[gap:gap + windows][keep]
            if h.size == 0:
                return
        slots = (h >> np.uint64(64 - COUNT_BITS)).astype(np.int64)
        unique_slots = np.unique(slots)
        self.counts[unique_slots] += 1
        reached = unique_slots[self.counts[unique_slots] == self.threshold]
        if reached.size == 0:
            return
        ranks = np.minimum(np.searchsorted(reached, slots), reached.size - 1)
        matched = np.flatnonzero(reached[ranks] == slots)
        event_slots, first = np.unique(slots[matched], return_index=True)
        chosen = matched[first]
        self.events.append((
            event_slots,
            h[chosen] >> SHIFT32,
            None if parent_a is None else parent_a[chosen],
            None if parent_b is None else parent_b[chosen],
        ))

    def finish_stage(self):
        length = LENGTHS[self.stage]
        seen = max(self.seen, 1)
        if self.events:
            slots = np.concatenate([e[0] for e in self.events])
            fps = np.concatenate([e[1] for e in self.events])
            df = self.counts[slots].astype(np.float64) / seen
            if self.stage == 0:
                value = np.maximum(1.0 - df, 0.0)
                keep = np.ones(df.size, dtype=bool)
            else:
                parent_a = np.concatenate([e[2] for e in self.events])
                parent_b = np.concatenate([e[3] for e in self.events])
                parent = np.minimum(self.previous[parent_a], self.previous[parent_b]).astype(np.float64)
                parent = np.maximum(parent / max(self.previous_seen, 1), 1e-9)
                novelty = np.clip(1.0 - df / parent, 0.0, 1.0)
                value = novelty * COVERAGE[length]
                keep = (df < LONG_DF_MAX) & (novelty >= MIN_NOVELTY)
            self.candidates.append((
                fps[keep], df[keep], value[keep],
                np.full(int(keep.sum()), self.stage == 0, dtype=bool),
            ))
        self.events = []
        recycled = self.previous
        self.previous = self.counts
        self.previous_seen = seen
        if recycled is None:
            self.counts = np.zeros(1 << COUNT_BITS, dtype=np.uint16)
        else:
            recycled.fill(0)
            self.counts = recycled
        self.seen = 0
        self.stage += 1
        if self.stage == len(LENGTHS):
            self.prepare_dictionary()

    def prepare_dictionary(self):
        self.counts = None
        self.previous = None
        if self.candidates:
            fps = np.concatenate([c[0] for c in self.candidates])
            df = np.concatenate([c[1] for c in self.candidates])
            value = np.concatenate([c[2] for c in self.candidates])
            is_first = np.concatenate([c[3] for c in self.candidates])
        else:
            fps = np.zeros(0, dtype=np.uint64)
            df = np.zeros(0)
            value = np.zeros(0)
            is_first = np.zeros(0, dtype=bool)
        self.candidates = []
        # Every frequent 4-gram stays, so it is never mistaken for a rare one.
        order = np.lexsort((-value, ~is_first))
        room = max(FEATURE_CAP, int(is_first.sum()))
        order = order[:room]
        fps, df, is_first = fps[order], df[order], is_first[order]
        keys, first = np.unique(fps, return_index=True)
        df = df[first]
        is_first = is_first[first]
        first_classes = 1 + np.searchsorted(FIRST_BOUNDS, df, side="right")
        long_classes = 9 + np.searchsorted(LONG_BOUNDS, df, side="right")
        self.keys = keys
        self.vals = np.where(is_first, first_classes, long_classes).astype(np.uint8)
        self.pre = _make_pre(keys)

    def statistics(self, text: bytes):
        if self.stat_seen >= STAT_SAMPLES or len(text) < LENGTHS[0]:
            return
        _, classes = _features(text, self.keys, self.vals, self.pre)
        self.class_rows += np.bincount(classes, minlength=NUM_CLASSES)
        self.stat_seen += 1

    def finish(self) -> bytes:
        while self.stage < len(LENGTHS):
            self.finish_stage()
        deltas = np.diff(self.keys.astype(np.int64), prepend=0).astype("<u4")
        body = zlib.compress(deltas.tobytes() + self.vals.astype(np.uint8).tobytes(), 9)
        shared_length = BLOB_HEAD_SIZE + len(body)
        if self.stat_seen:
            rows = self.class_rows / self.stat_seen
        else:
            rows = np.full(NUM_CLASSES, 4000.0)
        base = _learn_levels(rows, _slots_for(shared_length))
        return struct.pack(BLOB_HEAD, int(self.keys.size), *base.tolist()) + body


def _learn_levels(rows: np.ndarray, m: int) -> np.ndarray:
    """Water-filling: equations per gram of each class, centred on the typical partition's fit."""
    raw = np.full(NUM_CLASSES, -1000.0)
    for c in range(NUM_CLASSES):
        if WEIGHTS[c] > 0:
            raw[c] = math.log2(WEIGHTS[c] * (1.0 - DF_MID[c]) / max(float(rows[c]), 1.0))
    capacity = LOAD * m
    low, high = -60.0, 60.0
    for _ in range(60):
        mu = (low + high) / 2
        if float(np.dot(rows, np.clip(raw - mu, 0.0, KMAX))) > capacity:
            low = mu
        else:
            high = mu
    base = np.round(256.0 * (raw - high)) + (LEVELS // 2) * LEVEL_STEP
    return np.clip(base, -32000, 32000).astype(np.int64)


def train(partitions) -> bytes:
    trainer = _Trainer()
    per_stage = max(1, PARTITIONS // (len(LENGTHS) + 1))
    for i, text in enumerate(partitions):
        target = min(i // per_stage, len(LENGTHS))
        while trainer.stage < target:
            trainer.finish_stage()
        if i % STRIDE:
            continue
        if trainer.stage < len(LENGTHS):
            trainer.count(text)
        else:
            trainer.statistics(text)
    return trainer.finish()


# ----- the ribbon solver -----
def _solve(rows, m: int):
    """Solve the banded system; returns (solution bytes, failed tags), or None if too many fail."""
    starts, coefs, rhs, tags = rows[0], rows[1], rows[2], rows[3]
    order = np.argsort(starts, kind="stable")
    slots = [0] * m
    right = bytearray(m)
    fails = []
    for s, c, b, tag in zip(starts[order].tolist(), coefs[order].tolist(),
                            rhs[order].tolist(), tags[order].tolist()):
        while True:
            held = slots[s]
            if not held:
                slots[s] = c
                right[s] = b
                break
            c ^= held
            b ^= right[s]
            if not c:
                if b:
                    fails.append(tag)
                    if len(fails) > OV_CAP:
                        return None
                break
            shift = (c & -c).bit_length() - 1
            c >>= shift
            s += shift
    solution = bytearray(m)
    state = 0
    popcount = _popcount
    for i in range(m - 1, -1, -1):
        c = slots[i]
        if c:
            if right[i] ^ (popcount(state & c) & 1):
                solution[i] = 1
                state |= 1
        state = (state << 1) & MASK64
    packed = np.packbits(np.frombuffer(bytes(solution), dtype=np.uint8), bitorder="little").tobytes()
    return packed, fails


# ----- the two per-partition entry points -----
def build(text: bytes, shared: bytes) -> bytes:
    t = _tables(shared)
    h, c = _features(text, t.keys, t.vals, t.pre)
    present = np.bincount(c, minlength=NUM_CLASSES).astype(np.int64)
    expected = (t.kint @ present) / 256.0
    fits = np.flatnonzero(expected <= LOAD * t.m)
    level = int(fits[0]) if fits.size else LEVELS - 1
    for _ in range(2):
        solved = _solve(_rows(h, c, t.kint[level], t.m), t.m)
        if solved is not None:
            packed, fails = solved
            overflow = b"".join(tag.to_bytes(2, "little") for tag in fails)
            overflow = overflow + bytes(2 * OV_CAP - len(overflow))
            return bytes((level, len(fails))) + overflow + packed
        if level >= LEVELS - 1:
            break
        level = min(LEVELS - 1, level + 16)
    # Too many unsatisfiable equations: this partition simply can never be skipped.
    return bytes((FLAG_ALL_PASS, 0)) + bytes(t.size - HEADER_BYTES)


_current_shared = None
_current_plans = None
_current_tables = None


def _compile(query: bytes):
    t = _current_tables
    h, c = _features(query, t.keys, t.vals, t.pre)
    items = []
    if h.size:
        keep = t.active[c]
        h, c = h[keep], c[keep]
    if h.size:
        starts, coefs, rhs, tags, classes, thresholds = _rows(h, c, t.full, t.m)
        order = np.argsort(DF_MID[classes], kind="stable")
        for s, co, r, tag, cl, th in zip(starts[order].tolist(), coefs[order].tolist(),
                                         rhs[order].tolist(), tags[order].tolist(),
                                         classes[order].tolist(), thresholds[order].tolist()):
            a = t.z_off + (s >> 3)
            items.append((cl, th, (a, a + 9, s & 7, co, r, tag.to_bytes(2, "little"))))
    entry = (items, [None] * LEVELS)
    _current_plans[query] = entry
    return entry


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    global _current_shared, _current_plans, _current_tables
    if shared is not _current_shared:
        _current_tables = _tables(shared)
        _current_plans = _current_tables.plans
        _current_shared = shared
    level = summary[0]
    if level >= LEVELS:
        return True
    entry = _current_plans.get(query)
    if entry is None:
        entry = _compile(query)
    plan = entry[1][level]
    if plan is None:
        allowed = _current_tables.klist[level]
        plan = tuple([item for cl, th, item in entry[0] if allowed[cl] >= th][:MAX_TESTS])
        entry[1][level] = plan
    failed = summary[1]
    from_bytes = int.from_bytes
    popcount = _popcount
    for a, b, shift, coef, rhs, tag in plan:
        if (popcount((from_bytes(summary[a:b], "little") >> shift) & coef) & 1) != rhs:
            # A misaligned tag match only lets a partition through, so it stays sound.
            if failed and summary.find(tag, HEADER_BYTES, HEADER_BYTES + 2 * failed) >= 0:
                continue
            return False
    return True
# EVOLVE-BLOCK-END
