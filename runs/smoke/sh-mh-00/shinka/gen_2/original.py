# EVOLVE-BLOCK-START
import math
import struct
import zlib

import numpy as np

PARTITIONS = 6926
BUDGET_BYTES = 6_250
SHARED_CAP = 1_731_500  # charges exactly 250 bytes per partition
SUMMARY_BYTES = BUDGET_BYTES - math.ceil(SHARED_CAP / PARTITIONS)
TOTAL_BITS = SUMMARY_BYTES * 8

LENGTHS = (4, 5, 6, 8, 10, 13, 16)
COVERAGE = {4: 1.0, 5: 1.0, 6: 1.0, 8: 0.8, 10: 0.8, 13: 0.55, 16: 0.55}
STRIDE = 2
LOW_DF = 0.01
HIGH_DF = 0.90
MIN_NOVELTY = 0.15
FEATURE_CAP = 300_000
COUNT_BITS = 25
PRE_BITS = 24
SIG_SAMPLES = 256
STAT_SAMPLES = 64
FILL_TARGET = 0.40
RARE_LOAD = 0.51  # -ln(1 - 0.4): rare 4-grams per bit for a 40% fill
SKIP = 0xFFFF

MASK64 = (1 << 64) - 1
SECOND = np.uint64(0xC2B2AE3D27D4EB4F)
FINAL = np.uint64(0xFF51AFD7ED558CCD)
SHIFT32 = np.uint64(32)
LOW32 = np.uint64(0xFFFFFFFF)
MULTIPLIERS = {L: np.uint64((0x9E3779B97F4A7C15 + L * 0x2545F4914F6CDD1E) & MASK64) for L in LENGTHS}
WIDTH_MASKS = {L: np.uint64((1 << (8 * L)) - 1) for L in LENGTHS if L < 8}
EMPTY = np.zeros(0, dtype=np.int64)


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


class _Tables:
    __slots__ = ("keys", "vals", "pre", "m_e", "m_r", "plans")

    def __init__(self, keys, vals, m_e, m_r):
        self.keys = keys
        self.vals = vals
        self.pre = _make_pre(keys)
        self.m_e = m_e
        self.m_r = m_r
        self.plans = {}


_TABLES = {}


def _decode_shared(shared: bytes) -> _Tables:
    if not shared:
        return _Tables(np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint16), 0, TOTAL_BITS)
    count, m_e, m_r = struct.unpack_from("<III", shared, 0)
    raw = zlib.decompress(shared[12:])
    deltas = np.frombuffer(raw, dtype="<u4", count=count, offset=0)
    vals = np.frombuffer(raw, dtype="<u2", count=count, offset=4 * count).astype(np.uint16)
    keys = np.cumsum(deltas.astype(np.uint64), dtype=np.uint64)
    return _Tables(keys, vals, m_e, m_r)


def _tables(shared: bytes) -> _Tables:
    tables = _TABLES.get(shared)
    if tables is None:
        tables = _decode_shared(shared)
        _TABLES[shared] = tables
    return tables


def _positions(data: bytes, t: _Tables) -> np.ndarray:
    """Every summary bit implied by the data. Each bit depends only on one gram and the tables."""
    n = len(data)
    if n < LENGTHS[0]:
        return EMPTY
    c8 = _code8(data)
    parts = []
    for length in LENGTHS:
        if n < length:
            break
        h = _hash(c8, n, length)
        where, ranks = _match(h >> SHIFT32, t.keys, t.pre)
        if where.size:
            values = t.vals[ranks]
            values = values[values != SKIP]
            if values.size:
                parts.append(values.astype(np.int64))
        if length == LENGTHS[0] and t.m_r > 0:
            rare = np.ones(h.size, dtype=bool)
            rare[where] = False
            if rare.any():
                slots = ((h[rare] & LOW32) * np.uint64(t.m_r)) >> SHIFT32
                parts.append(slots.astype(np.int64) + t.m_e)
    return np.concatenate(parts) if parts else EMPTY


# ----- training: Apriori count stages, then a signature stage, then bit packing -----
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
        self.pre = None
        self.df = None
        self.value = None
        self.is_first = None
        self.words = None
        self.sig_seen = 0
        self.rare_total = 0
        self.rare_seen = 0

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
                keep = (df < HIGH_DF) & (novelty >= MIN_NOVELTY)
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
            self.prepare_signatures()

    def prepare_signatures(self):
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
        fps, df, value, is_first = fps[order], df[order], value[order], is_first[order]
        keys, first = np.unique(fps, return_index=True)
        self.keys = keys
        self.df = df[first]
        self.value = value[first]
        self.is_first = is_first[first]
        self.pre = _make_pre(keys)
        self.words = np.zeros((keys.size, SIG_SAMPLES // 64), dtype=np.uint64)

    def signature(self, text: bytes):
        if self.sig_seen >= SIG_SAMPLES:
            return
        n = len(text)
        if n < LENGTHS[0]:
            return
        c8 = _code8(text)
        found = []
        for length in LENGTHS:
            if n < length:
                break
            h = _hash(c8, n, length)
            where, ranks = _match(h >> SHIFT32, self.keys, self.pre)
            if ranks.size:
                found.append(ranks)
            if length == LENGTHS[0] and self.rare_seen < STAT_SAMPLES:
                rare = np.ones(h.size, dtype=bool)
                rare[where] = False
                self.rare_total += int(np.unique(h[rare]).size)
                self.rare_seen += 1
        if found:
            present = np.unique(np.concatenate(found))
            j = self.sig_seen
            self.words[present, j // 64] |= np.uint64(1) << np.uint64(j % 64)
        self.sig_seen += 1

    def finish(self) -> bytes:
        while self.stage < len(LENGTHS):
            self.finish_stage()
        if self.rare_seen:
            wanted = self.rare_total / self.rare_seen / RARE_LOAD
        else:
            wanted = 0.3 * TOTAL_BITS
        m_r = int(min(max(wanted, 0.10 * TOTAL_BITS), 0.45 * TOTAL_BITS))
        m_e = TOTAL_BITS - m_r
        return _pack_and_serialize(self, m_e, m_r)


def _pack(order, signatures, dfs, sample_count):
    """Walk features in signature order, closing a bit when its measured fill reaches the target."""
    assignment = {}
    fills = []
    current = 0
    extra = 0.0
    estimate = 0.0
    occupied = False
    for k in order:
        s = signatures[k]
        if s:
            merged = current | s
            merged_extra = extra
        else:
            merged = current
            merged_extra = extra + dfs[k]
        if merged != current or not occupied:
            merged_estimate = bin(merged).count("1") / sample_count + merged_extra
        else:
            merged_estimate = estimate + (merged_extra - extra)
        if occupied and merged_estimate > FILL_TARGET:
            fills.append(estimate)
            current = s
            extra = 0.0 if s else dfs[k]
            estimate = bin(current).count("1") / sample_count + extra
        else:
            current, extra, estimate = merged, merged_extra, merged_estimate
        occupied = True
        assignment[k] = len(fills)
    if occupied:
        fills.append(estimate)
    return assignment, fills


def _serialize(keys, vals, m_e, m_r) -> bytes:
    deltas = np.diff(keys.astype(np.int64), prepend=0).astype("<u4")
    raw = deltas.tobytes() + vals.astype("<u2").tobytes()
    return struct.pack("<III", keys.size, m_e, m_r) + zlib.compress(raw, 9)


def _pack_and_serialize(trainer, m_e, m_r) -> bytes:
    keys = trainer.keys
    count = keys.size
    is_stop = trainer.is_first & (trainer.df >= HIGH_DF)
    items = np.flatnonzero(~is_stop)
    if items.size == 0:
        blob = _serialize(keys, np.full(count, SKIP, dtype=np.uint16), m_e, m_r)
        return blob if len(blob) <= SHARED_CAP else b""

    words = trainer.words
    raw_rows = words.tobytes()
    width = words.shape[1] * 8
    signatures = [int.from_bytes(raw_rows[i * width:(i + 1) * width], "little") for i in range(count)]
    dfs = trainer.df.tolist()
    sample_count = max(trainer.sig_seen, 1)

    rank = np.full(count, count, dtype=np.int64)
    rank[items[np.argsort(-trainer.value[items], kind="stable")]] = np.arange(items.size)
    columns = tuple(words[items, c] for c in range(words.shape[1] - 1, -1, -1))
    signature_order = items[np.lexsort(columns)]

    def attempt(n):
        return _pack(signature_order[rank[signature_order] < n].tolist(), signatures, dfs, sample_count)

    low, high = 0, int(items.size)
    if len(attempt(high)[1]) > m_e:
        high -= 1
        while low < high:
            middle = (low + high + 1) // 2
            if len(attempt(middle)[1]) <= m_e:
                low = middle
            else:
                high = middle - 1
    else:
        low = high
    top = low

    while True:
        assignment, fills = attempt(top)
        # Bit numbers rise with fill, so a sorted query plan tests the likeliest pruners first.
        by_fill = np.argsort(np.asarray(fills, dtype=np.float64), kind="stable") if fills else EMPTY
        relabel = np.zeros(len(fills), dtype=np.int64)
        relabel[by_fill] = np.arange(len(fills))
        vals = np.full(count, SKIP, dtype=np.uint16)
        selected = np.zeros(count, dtype=bool)
        for k, b in assignment.items():
            vals[k] = relabel[b]
            selected[k] = True
        keep = trainer.is_first | selected
        blob = _serialize(keys[keep], vals[keep], m_e, m_r)
        if len(blob) <= SHARED_CAP:
            return blob
        if top == 0:
            return b""
        top = int(top * 0.85)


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
            trainer.signature(text)
    return trainer.finish()


# ----- the two per-partition entry points -----
def build(text: bytes, shared: bytes) -> bytes:
    positions = _positions(text, _tables(shared))
    bits = np.zeros(TOTAL_BITS, dtype=bool)
    if positions.size:
        bits[positions] = True
    return np.packbits(bits, bitorder="little").tobytes()


_current_shared = None
_current_plans = None
_current_tables = None


def _compile(query: bytes):
    positions = np.unique(_positions(query, _current_tables)).tolist()
    plan = tuple((p >> 3, 1 << (p & 7)) for p in positions)
    _current_plans[query] = plan
    return plan


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    global _current_shared, _current_plans, _current_tables
    if shared is not _current_shared:
        _current_tables = _tables(shared)
        _current_plans = _current_tables.plans
        _current_shared = shared
    plan = _current_plans.get(query)
    if plan is None:
        plan = _compile(query)
    for byte, mask in plan:
        if not summary[byte] & mask:
            return False
    return True
# EVOLVE-BLOCK-END
