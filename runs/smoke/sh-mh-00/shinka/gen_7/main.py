# EVOLVE-BLOCK-START
import math
import struct
import zlib

import numpy as np

PARTITIONS = 6926
BUDGET_BYTES = 6_250
SHARED_CAP = 1_731_500  # never charge more than 250 bytes per partition
SHARED_GUESS = 1_400_000  # first estimate of the shared size, refined from the real blob
TOTAL_BITS = (BUDGET_BYTES - math.ceil(SHARED_CAP / PARTITIONS)) * 8
HEADER_BYTES = 2      # the partition's ribbon level

LENGTHS = (4, 6, 10, 16)
STRIDE = 2
LOW_DF = 0.01
E_LOW = 0.20          # at or above: exact-bit tier; below: medium tier
HIGH_DF = 0.999
E_MIN_GAIN = 0.10
M_MIN_NOVELTY = 0.30
E_CAP = 150_000
M_CAP = 200_000
M_MASS = 7_000.0      # expected medium dictionary grams per partition in the ribbon
E_BITS = 15_000
F_BITS = 6_000        # signature-packed mid-df 4-grams
F_LOW = 0.10
F_HIGH = 0.90
TAU_E = 0.75          # a shared bit keeps this share of a member's skippable partitions
TAU_F = 0.60
WINDOW = 8            # recent bits a feature may join
RIBBON_TARGET = 0.92  # average keys per ribbon bit, which sets the stop-list cutoff
RIBBON_LOAD = 0.96    # equations per ribbon bit that each partition fills up to
RIBBON_WIDTH = 64
CUT_MIN = 0.08
CUT_MAX = 0.90
COUNT_BITS = 25
PRE_BITS = 24
SIG_SAMPLES = 512
SIG_RESERVE = 1100    # partitions at the end of the stream kept for the signature stage
STAT_SAMPLES = 64
SEARCH_STEPS = 10
SKIP = 0xFFFF
RIBBON = 0xFFFE       # dictionary value: this gram is a ribbon key
EDGES = np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])

KIND_FIRST = 0
KIND_EXACT = 1
KIND_MEDIUM = 2
KIND_PACKED_FIRST = 3

MASK64 = (1 << 64) - 1
SECOND = np.uint64(0xC2B2AE3D27D4EB4F)
FINAL = np.uint64(0xFF51AFD7ED558CCD)
SHIFT32 = np.uint64(32)
LOW32 = np.uint64(0xFFFFFFFF)
K_A = np.uint64(0xD6E8FEB86659FD93)
K_B = np.uint64(0xC4CEB9FE1A85EC53)
K_C = np.uint64(0x9FB21C651E98DF25)
K_D = np.uint64(0xE7037ED1A0B428DB)
SALTS = (np.uint64(0), np.uint64(0x9E3779B97F4A7C15))
MULTIPLIERS = {L: np.uint64((0x9E3779B97F4A7C15 + L * 0x2545F4914F6CDD1E) & MASK64) for L in LENGTHS}
WIDTH_MASKS = {L: np.uint64((1 << (8 * L)) - 1) for L in LENGTHS if L < 8}
EMPTY = np.zeros(0, dtype=np.int64)
EMPTY_HASHES = np.zeros(0, dtype=np.uint64)

try:
    _popcount = int.bit_count
except AttributeError:
    def _popcount(x):
        return bin(x).count("1")


def _ribbon_bits(shared_length: int, prefix: int) -> int:
    """The ribbon takes every whole byte the budget leaves after the header and the exact bits."""
    total = BUDGET_BYTES - math.ceil(shared_length / PARTITIONS)
    return (total - HEADER_BYTES - (prefix + 7) // 8) * 8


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
    __slots__ = ("keys", "vals", "pre", "prefix", "m_r", "base", "plans")

    def __init__(self, keys, vals, prefix, m_r):
        self.keys = keys
        self.vals = vals
        self.pre = _make_pre(keys)
        self.prefix = prefix
        self.m_r = m_r
        self.base = HEADER_BYTES + (prefix + 7) // 8
        self.plans = {}


_TABLES = {}


def _decode_shared(shared: bytes) -> _Tables:
    if not shared:
        return _Tables(
            np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint16), 0, _ribbon_bits(0, 0),
        )
    count, prefix, m_r = struct.unpack_from("<III", shared, 0)
    raw = zlib.decompress(shared[12:])
    deltas = np.frombuffer(raw, dtype="<u4", count=count, offset=0)
    vals = np.frombuffer(raw, dtype="<u2", count=count, offset=4 * count).astype(np.uint16)
    keys = np.cumsum(deltas.astype(np.uint64), dtype=np.uint64)
    return _Tables(keys, vals, prefix, m_r)


def _tables(shared: bytes) -> _Tables:
    tables = _TABLES.get(shared)
    if tables is None:
        tables = _decode_shared(shared)
        _TABLES[shared] = tables
    return tables


def _features(data: bytes, t: _Tables):
    """The exact bits and the ribbon keys of the data. Each depends only on one gram and the tables."""
    n = len(data)
    if n < LENGTHS[0]:
        return EMPTY, EMPTY_HASHES
    c8 = _code8(data)
    bits = []
    hashes = []
    for length in LENGTHS:
        if n < length:
            break
        h = _hash(c8, n, length)
        where, ranks = _match(h >> SHIFT32, t.keys, t.pre)
        if where.size:
            values = t.vals[ranks]
            exact = values < RIBBON
            if exact.any():
                bits.append(values[exact].astype(np.int64))
            in_ribbon = values == RIBBON
            if in_ribbon.any():
                hashes.append(h[where[in_ribbon]])
        if length == LENGTHS[0]:
            rare = np.ones(h.size, dtype=bool)
            rare[where] = False
            if rare.any():
                hashes.append(h[rare])
    positions = np.concatenate(bits) if bits else EMPTY
    keys = np.unique(np.concatenate(hashes)) if hashes else EMPTY_HASHES
    return positions, keys


# ----- the ribbon: a homogeneous linear system over GF(2) -----
def _priority(h: np.ndarray) -> np.ndarray:
    return ((h * K_D) >> np.uint64(56)).astype(np.int64)


def _equation(h: np.ndarray, salt: int, span: int):
    """Each key's start in [0, span) and its odd 64-bit coefficient."""
    a = (h + SALTS[salt]) * K_A
    a = a ^ (a >> SHIFT32)
    b = a * K_B
    b = b ^ (b >> np.uint64(29))
    starts = ((b & LOW32) * np.uint64(span)) >> SHIFT32
    c = a * K_C
    c = (c ^ (c >> np.uint64(31))) | np.uint64(1)
    return starts.astype(np.int64), c


def _solve_ribbon(starts: np.ndarray, coefs: np.ndarray, m: int, seed: int) -> bytes:
    """A solution with even parity on every equation. Homogeneous, so it always exists."""
    order = np.argsort(starts, kind="stable")
    rows = [0] * m
    for s, c in zip(starts[order].tolist(), coefs[order].tolist()):
        while True:
            r = rows[s]
            if not r:
                rows[s] = c
                break
            c ^= r
            if not c:
                break  # implied by the rows already stored
            shift = (c & -c).bit_length() - 1
            c >>= shift
            s += shift
    free = np.random.RandomState(seed & 0x7FFFFFFF).randint(0, 2, size=m).tolist()
    solution = [0] * m
    window = 0  # bit j holds solution[i + j]
    mask = (1 << RIBBON_WIDTH) - 1
    popcount = _popcount
    for i in range(m - 1, -1, -1):
        window = (window << 1) & mask
        r = rows[i]
        if r:
            if popcount(r & window) & 1:
                window |= 1
        elif free[i]:
            window |= 1
        solution[i] = window & 1
    return np.packbits(np.array(solution, dtype=np.uint8), bitorder="little").tobytes()


def _ribbon(hashes: np.ndarray, m: int):
    """The partition's level and ribbon bytes: equations with need < level are in the system."""
    u = _priority(hashes)
    counts = np.bincount(np.concatenate((u, u + 256)), minlength=512)
    level = int(np.searchsorted(np.cumsum(counts), int(RIBBON_LOAD * m), side="right"))
    span = m - RIBBON_WIDTH + 1
    first = u < level
    second = u + 256 < level
    starts_a, coefs_a = _equation(hashes[first], 0, span)
    starts_b, coefs_b = _equation(hashes[second], 1, span)
    starts = np.concatenate((starts_a, starts_b))
    coefs = np.concatenate((coefs_a, coefs_b))
    return level, _solve_ribbon(starts, coefs, m, int(hashes.size) + 1)


# ----- training: Apriori count stages, then a signature stage, then bit packing -----
class _Trainer:
    def __init__(self):
        self.stage = 0
        planned = max(1, ((PARTITIONS - SIG_RESERVE) // len(LENGTHS)) // STRIDE)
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
        self.kind = None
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
        seen = max(self.seen, 1)
        if self.events:
            slots = np.concatenate([e[0] for e in self.events])
            fps = np.concatenate([e[1] for e in self.events])
            df = self.counts[slots].astype(np.float64) / seen
            if self.stage == 0:
                # Mid-df 4-grams compete for packed bits; the most discriminating come first.
                packed = (df >= F_LOW) & (df <= F_HIGH)
                kind = np.where(packed, KIND_PACKED_FIRST, KIND_FIRST).astype(np.uint8)
                self.candidates.append((fps, df, df * (1.0 - df), kind))
            else:
                parent_a = np.concatenate([e[2] for e in self.events])
                parent_b = np.concatenate([e[3] for e in self.events])
                parent = np.minimum(self.previous[parent_a], self.previous[parent_b]).astype(np.float64)
                parent = np.maximum(parent / max(self.previous_seen, 1), 1e-9)
                novelty = np.clip(1.0 - df / parent, 0.0, 1.0)
                if self.stage == 1:
                    # 4-gram parents are not exact bits, so a 6-gram gets its full worth.
                    gain = np.ones(df.size)
                else:
                    gain = np.clip((parent - df) / np.maximum(1.0 - df, 1e-9), 0.0, 1.0)
                is_e = df >= E_LOW
                mass_e = max(float(df[is_e].sum()), 1e-9)
                mass_m = max(float(df[~is_e].sum()), 1e-9)
                value = np.where(is_e, df / mass_e * gain, novelty / mass_m)
                keep = (is_e & (df < HIGH_DF) & (gain >= E_MIN_GAIN)) | (~is_e & (novelty >= M_MIN_NOVELTY))
                kind = np.where(is_e, KIND_EXACT, KIND_MEDIUM).astype(np.uint8)
                self.candidates.append((fps[keep], df[keep], value[keep], kind[keep]))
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
            kind = np.concatenate([c[3] for c in self.candidates])
        else:
            fps = np.zeros(0, dtype=np.uint64)
            df = np.zeros(0)
            value = np.zeros(0)
            kind = np.zeros(0, dtype=np.uint8)
        self.candidates = []
        firsts = np.flatnonzero((kind == KIND_FIRST) | (kind == KIND_PACKED_FIRST))
        exact = np.flatnonzero(kind == KIND_EXACT)
        exact = exact[np.argsort(-value[exact], kind="stable")][:E_CAP]
        medium = np.flatnonzero(kind == KIND_MEDIUM)
        medium = medium[np.argsort(-value[medium], kind="stable")][:M_CAP]
        order = np.concatenate((firsts, exact, medium))
        keys, first = np.unique(fps[order], return_index=True)
        chosen = order[first]
        self.keys = keys
        self.df = df[chosen]
        self.value = value[chosen]
        self.kind = kind[chosen]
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
        return _pack_and_serialize(self)


def _pack(order, signatures, dfs, sample_count, tau):
    """Each feature joins a recent bit if that bit still keeps tau of every member's skippable share."""
    assignment = {}
    unions = []
    extras = []
    lows = []
    fills = []
    popcount = _popcount
    for k in order:
        s = signatures[k]
        d = dfs[k]
        if s:
            own = popcount(s) / sample_count
            added = 0.0
        else:
            own = d
            added = d
        best = -1
        best_fill = 2.0
        for b in range(len(unions) - 1, max(len(unions) - WINDOW, 0) - 1, -1):
            fill = popcount(unions[b] | s) / sample_count + extras[b] + added
            if fill < best_fill:
                low = lows[b] if lows[b] < own else own
                if 1.0 - fill >= tau * (1.0 - low):
                    best = b
                    best_fill = fill
        if best < 0:
            assignment[k] = len(unions)
            unions.append(s)
            extras.append(added)
            lows.append(own)
            fills.append(own)
        else:
            assignment[k] = best
            unions[best] |= s
            extras[best] += added
            if own < lows[best]:
                lows[best] = own
            fills[best] = best_fill
    return assignment, fills


class _Tier:
    """The features of one tier: packed in signature order, cut off by value rank."""

    def __init__(self, trainer, tag, signatures, dfs, sample_count, tau, limit):
        self.signatures = signatures
        self.dfs = dfs
        self.sample_count = sample_count
        self.tau = tau
        self.limit = limit
        items = np.flatnonzero(trainer.kind == tag)
        self.size = int(items.size)
        self.rank = np.full(trainer.keys.size, trainer.keys.size, dtype=np.int64)
        self.rank[items[np.argsort(-trainer.value[items], kind="stable")]] = np.arange(items.size)
        if items.size:
            words = trainer.words
            columns = tuple(words[items, c] for c in range(words.shape[1] - 1, -1, -1))
            bucket = np.digitize(trainer.df[items], EDGES)
            self.ordered = items[np.lexsort(columns + (bucket,))]
        else:
            self.ordered = items

    def attempt(self, n):
        chosen = self.ordered[self.rank[self.ordered] < n].tolist()
        return _pack(chosen, self.signatures, self.dfs, self.sample_count, self.tau)

    def fit(self):
        """The largest top-n by value (found by bisection) that fits the tier's bit limit."""
        if self.size == 0 or len(self.attempt(self.size)[1]) <= self.limit:
            return self.size
        low, high = 0, self.size - 1
        for _ in range(SEARCH_STEPS):
            if low >= high:
                break
            middle = (low + high + 1) // 2
            if len(self.attempt(middle)[1]) <= self.limit:
                low = middle
            else:
                high = middle - 1
        return low


def _serialize(keys, vals, prefix, m_r) -> bytes:
    deltas = np.diff(keys.astype(np.int64), prepend=0).astype("<u4")
    raw = deltas.tobytes() + vals.astype("<u2").tobytes()
    return struct.pack("<III", keys.size, prefix, m_r) + zlib.compress(raw, 9)


def _stop_cutoff(first_dfs, other_mass, m_r) -> float:
    """The df above which 4-grams leave the ribbon, chosen to hold its average load at RIBBON_TARGET."""
    if first_dfs.size == 0:
        return CUT_MAX
    ascending = np.sort(first_dfs)
    room = RIBBON_TARGET * m_r - other_mass
    at = int(np.searchsorted(np.cumsum(ascending), room))
    cut = float(ascending[at]) if at < ascending.size else CUT_MAX
    return min(max(cut, CUT_MIN), CUT_MAX)


def _pack_and_serialize(trainer) -> bytes:
    keys = trainer.keys
    count = keys.size
    kinds = trainer.kind.tolist()
    raw_rows = trainer.words.tobytes()
    width = trainer.words.shape[1] * 8
    signatures = [
        int.from_bytes(raw_rows[i * width:(i + 1) * width], "little")
        if kinds[i] == KIND_EXACT or kinds[i] == KIND_PACKED_FIRST else 0
        for i in range(count)
    ]
    dfs = trainer.df.tolist()
    sample_count = max(trainer.sig_seen, 1)
    rare_mass = trainer.rare_total / trainer.rare_seen if trainer.rare_seen else 0.3 * TOTAL_BITS

    exact = _Tier(trainer, KIND_EXACT, signatures, dfs, sample_count, TAU_E, E_BITS)
    packed = _Tier(trainer, KIND_PACKED_FIRST, signatures, dfs, sample_count, TAU_F, F_BITS)
    assignment_e, fills_e = exact.attempt(exact.fit())
    assignment_f, fills_f = packed.attempt(packed.fit())
    m_e = len(fills_e)
    prefix = m_e + len(fills_f)

    base_vals = np.full(count, SKIP, dtype=np.uint16)
    base_selected = np.zeros(count, dtype=bool)
    for k, b in assignment_e.items():
        base_vals[k] = b
        base_selected[k] = True
    for k, b in assignment_f.items():
        base_vals[k] = m_e + b
        base_selected[k] = True

    is_first = (trainer.kind == KIND_FIRST) | (trainer.kind == KIND_PACKED_FIRST)
    # 4-grams with a packed bit have left the ribbon, so they no longer count against it.
    free_first = is_first & ~base_selected
    free_dfs = trainer.df[free_first]

    medium = np.flatnonzero(trainer.kind == KIND_MEDIUM)
    medium = medium[np.argsort(-trainer.value[medium], kind="stable")]
    masses = np.cumsum(trainer.df[medium])
    top_m = int(np.searchsorted(masses, M_MASS, side="right"))

    while True:
        chosen = medium[:top_m]
        medium_mass = float(masses[top_m - 1]) if top_m else 0.0
        vals = base_vals.copy()
        selected = base_selected.copy()
        vals[chosen] = RIBBON
        selected[chosen] = True
        estimate = SHARED_GUESS
        blob = b""
        for _ in range(2):
            m_r = _ribbon_bits(estimate, prefix)
            cut = _stop_cutoff(free_dfs, rare_mass + medium_mass, m_r)
            keep = selected | (free_first & (trainer.df >= cut))
            blob = _serialize(keys[keep], vals[keep], prefix, m_r)
            estimate = len(blob)
        if len(blob) <= SHARED_CAP:
            # The header has a fixed size, so the ribbon can take every byte the real charge leaves.
            final_m_r = _ribbon_bits(len(blob), prefix)
            kept = struct.unpack_from("<I", blob, 0)[0]
            return struct.pack("<III", kept, prefix, final_m_r) + blob[12:]
        if top_m == 0:
            return b""
        top_m = int(top_m * 0.8)


def train(partitions) -> bytes:
    trainer = _Trainer()
    per_stage = max(1, (PARTITIONS - SIG_RESERVE) // len(LENGTHS))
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
    tables = _tables(shared)
    positions, hashes = _features(text, tables)
    bits = np.zeros(tables.prefix, dtype=bool)
    if positions.size:
        bits[positions] = True
    packed = np.packbits(bits, bitorder="little").tobytes() if tables.prefix else b""
    level, ribbon = _ribbon(hashes, tables.m_r)
    return struct.pack("<H", level) + packed + ribbon


_current_shared = None
_current_plans = None
_current_tables = None


def _compile(query: bytes):
    t = _current_tables
    positions, hashes = _features(query, t)
    probes = []
    if hashes.size:
        span = t.m_r - RIBBON_WIDTH + 1
        u = _priority(hashes).tolist()
        for salt in (0, 1):
            starts, coefs = _equation(hashes, salt, span)
            offset = 256 * salt
            for need, s, c in zip(u, starts.tolist(), coefs.tolist()):
                lo = t.base + (s >> 3)
                probes.append((need + offset, lo, lo + 9, s & 7, c))
        probes.sort(key=lambda probe: probe[0])
    exact = tuple(
        (HEADER_BYTES + (p >> 3), 1 << (p & 7)) for p in np.unique(positions).tolist()
    )
    plan = (tuple(probes), exact)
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
    probes, exact = plan
    level = summary[0] | (summary[1] << 8)
    for need, lo, hi, shift, coef in probes:
        if need >= level:
            break  # sorted by need: no later equation is in this partition's system
        if _popcount((int.from_bytes(summary[lo:hi], "little") >> shift) & coef) & 1:
            return False
    for byte, mask in exact:
        if not summary[byte] & mask:
            return False
    return True
# EVOLVE-BLOCK-END
