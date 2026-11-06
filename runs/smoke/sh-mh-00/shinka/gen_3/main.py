# EVOLVE-BLOCK-START
import hashlib
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926

LENGTHS = (4, 5, 6, 7, 8, 10, 12, 16)
QUERY_LENGTHS = (6, 10, 16)
STRIDE = 28            # count document frequencies on every STRIDE-th partition
RETAIN_EVERY = 4       # keep the raw text of every RETAIN_EVERY-th sampled partition
SLOT_BITS = 28
WORKLOAD = 150_000     # simulated queries per query length
ROUNDS = 24
RESERVE = 300          # bytes per partition expected to pay for the shared summary
EXACT_FRAC = 0.45      # share of the bits used as exact one-gram-one-bit flags
BLOOM_N4 = 0.5         # expected low-frequency 4-grams per Bloom bit
BLOOM_LOAD = 0.7       # expected total items per Bloom bit
PHI = 0.5              # modelled Bloom false-positive rate
STORE_EPS = 0.0032     # shared storage cost of one list key, in units of Bloom items

M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
C3 = 0x165667B19E3779F9
C4 = 0xFF51AFD7ED558CCD
NC1, NC2, NC4 = np.uint64(C1), np.uint64(C2), np.uint64(C4)
S29, S31, S32 = np.uint64(29), np.uint64(31), np.uint64(32)
LOW32 = np.uint64(0xFFFFFFFF)
MASKS = {L: np.uint64((1 << (8 * L)) - 1) for L in range(1, 8)}


def _bytes_of(text: bytes) -> np.ndarray:
    if not text:
        return np.zeros(0, dtype=np.uint8)
    return np.frombuffer(text, dtype=np.uint8)


def _words(buf: np.ndarray) -> np.ndarray:
    """For each position, the next 8 bytes (zero padded) as a little-endian integer."""
    n = len(buf)
    if n == 0:
        return np.zeros(0, dtype=np.uint64)
    pad = buf.tobytes() + b"\0" * 8
    view = np.ndarray(shape=(n,), dtype="<u8", buffer=pad, strides=(1,))
    return view.astype(np.uint64)


def _mix(a: np.ndarray, b, L: int) -> np.ndarray:
    x = a * NC1 + np.uint64((L * C3) & M64)
    if b is not None:
        x = x + b * NC2
    x = x ^ (x >> S31)
    x = x * NC4
    return x ^ (x >> S29)


def _grams(w: np.ndarray, n: int, L: int) -> np.ndarray:
    """Hash of every window of length L."""
    windows = n - L + 1
    if windows <= 0:
        return np.zeros(0, dtype=np.uint64)
    if L < 8:
        return _mix(w[:windows] & MASKS[L], None, L)
    if L == 8:
        return _mix(w[:windows], None, L)
    return _mix(w[:windows], w[L - 8:L - 8 + windows], L)


def _grams_at(w: np.ndarray, positions: np.ndarray, L: int) -> np.ndarray:
    if L < 8:
        return _mix(w[positions] & MASKS[L], None, L)
    if L == 8:
        return _mix(w[positions], None, L)
    return _mix(w[positions], w[positions + L - 8], L)


def _hash_gram(gram: bytes, L: int) -> int:
    """The Python twin of _mix; must agree with it exactly."""
    a = int.from_bytes(gram[:8], "little")
    b = int.from_bytes(gram[-8:], "little") if L > 8 else 0
    x = (a * C1 + b * C2 + L * C3) & M64
    x ^= x >> 31
    x = (x * C4) & M64
    return x ^ (x >> 29)


def _select(row_key, row_q, row_is4, cur, norm, counter, sampled, t4, d_target, capacity, max_list):
    """Batched greedy choice of exact-bit grams and Bloom-list grams on the simulated workload."""
    keys, fid = np.unique(row_key, return_inverse=True)
    fid = fid.reshape(-1).astype(np.int64)
    qid = row_q.astype(np.int64)
    count_f = counter[keys.astype(np.int64) >> (32 - SLOT_BITS)].astype(np.float64)
    p = count_f / sampled
    F = len(keys)
    is4 = np.zeros(F, dtype=bool)
    is4[fid[row_is4]] = True
    bloomable = ~(is4 & (count_f < t4))
    pb = p + (1.0 - p) * PHI
    sel_e = np.zeros(F, dtype=bool)
    sel_b = np.zeros(F, dtype=bool)
    used_capacity = 0.0
    used_exact = 0

    for r in range(ROUNDS):
        left = ROUNDS - r
        # Bloom list: the best gain per unit of expected load.
        room = (capacity - used_capacity) / left
        count_room = max_list - int(sel_b.sum())
        if room > 0 and count_room > 0:
            delta = cur[qid] - pb[fid]
            keep = delta > 0
            gain = np.bincount(fid[keep], weights=norm[qid[keep]] * delta[keep], minlength=F)
            ratio = gain / (p + STORE_EPS)
            ratio[~bloomable | sel_b | sel_e] = 0.0
            nz = np.flatnonzero(ratio > 0)
            if len(nz):
                order = nz[np.argsort(-ratio[nz])]
                take = int(np.searchsorted(np.cumsum(p[order]), room, side="right"))
                chosen = order[:min(max(take, 1), count_room)]
                sel_b[chosen] = True
                used_capacity += float(p[chosen].sum())
                now = np.zeros(F, dtype=bool)
                now[chosen] = True
                mask = now[fid]
                np.minimum.at(cur, qid[mask], pb[fid[mask]])
        # Exact bits: the best total gain, each costing one bit.
        batch = int(math.ceil((d_target - used_exact) / left))
        if batch > 0:
            delta = cur[qid] - p[fid]
            keep = delta > 0
            gain = np.bincount(fid[keep], weights=norm[qid[keep]] * delta[keep], minlength=F)
            gain[sel_e] = 0.0
            nz = np.flatnonzero(gain > 0)
            if len(nz):
                if batch < len(nz):
                    chosen = nz[np.argpartition(gain[nz], -batch)[-batch:]]
                else:
                    chosen = nz
                sel_e[chosen] = True
                used_exact += len(chosen)
                upgraded = chosen[sel_b[chosen]]
                if len(upgraded):
                    used_capacity -= float(p[upgraded].sum())
                    sel_b[upgraded] = False
                now = np.zeros(F, dtype=bool)
                now[chosen] = True
                mask = now[fid]
                np.minimum.at(cur, qid[mask], p[fid[mask]])

    exact = keys[sel_e]
    list_mask = sel_b & ~sel_e
    return exact, keys[list_mask & ~is4], keys[list_mask & is4]


def train(partitions) -> bytes:
    counter = np.zeros(1 << SLOT_BITS, dtype=np.uint8)
    retained = []
    sampled = 0
    slot_shift = np.uint64(64 - SLOT_BITS)
    for i, text in enumerate(partitions):
        if i % STRIDE or sampled >= 255:
            continue
        buf = _bytes_of(text)
        w = _words(buf)
        n = len(buf)
        for L in LENGTHS:
            h = _grams(w, n, L)
            if len(h):
                slots = np.unique((h >> slot_shift).astype(np.uint32)).astype(np.int64)
                counter[slots] += 1
        if sampled % RETAIN_EVERY == 0:
            retained.append(bytes(text))
        sampled += 1
    if not retained:
        return b""

    total_bits = (BUDGET_BYTES - RESERVE) * 8
    d_target = int(total_bits * EXACT_FRAC)
    m_est = total_bits - d_target
    c_lo = max(2, int(round(0.02 * sampled)))
    c_hi = max(c_lo + 1, int(math.ceil(0.97 * sampled)))
    key_shift = 32 - SLOT_BITS

    # The 4-gram cut: 4-grams at or above t4 leave the Bloom filter unless chosen below.
    hist = np.zeros(256, dtype=np.int64)
    frequent4 = []
    for text in retained:
        buf = _bytes_of(text)
        h = np.unique(_grams(_words(buf), len(buf), 4))
        key = (h >> S32).astype(np.uint32)
        count = counter[key.astype(np.int64) >> key_shift]
        hist += np.bincount(count, minlength=256)[:256]
        frequent4.append(key[count >= c_lo])
    cum = np.cumsum(hist) / len(retained)
    t_hi = max(c_lo, int(math.ceil(0.35 * sampled)))
    t4 = c_lo
    for t in range(t_hi, c_lo - 1, -1):
        if cum[t - 1] <= BLOOM_N4 * m_est:
            t4 = t
            break
    n4 = float(cum[t4 - 1])
    capacity = max(0.0, BLOOM_LOAD * m_est - n4)
    candidates4 = np.unique(np.concatenate(frequent4)) if frequent4 else np.zeros(0, dtype=np.uint32)
    stop = candidates4[counter[candidates4.astype(np.int64) >> key_shift] >= t4]
    del frequent4

    # Simulated workload: substrings of the retained text, whole UTF-8 characters.
    rng = np.random.default_rng(2024)
    per_partition = max(1, WORKLOAD // len(retained))
    row_key, row_q, row_is4 = [], [], []
    q_count, q_low4, q_cell = [], [], []
    offset = 0
    for text in retained:
        buf = _bytes_of(text)
        n = len(buf)
        w = _words(buf)
        for ql_index, QL in enumerate(QUERY_LENGTHS):
            if n < QL + 1:
                continue
            pos = rng.integers(0, n - QL + 1, per_partition)
            ok = (buf[pos] & 0xC0) != 0x80
            ends = pos + QL
            inside = ends < n
            ok[inside] &= (buf[ends[inside]] & 0xC0) != 0x80
            pos = pos[ok]
            nq = len(pos)
            if nq == 0:
                continue
            qids = np.arange(offset, offset + nq, dtype=np.int32)
            low4 = np.zeros(nq, dtype=np.int32)
            own = np.zeros(nq, dtype=np.int64)
            for L in LENGTHS:
                if L > QL:
                    break
                for j in range(QL - L + 1):
                    x = _grams_at(w, pos + j, L)
                    key = (x >> S32).astype(np.uint32)
                    count = counter[key.astype(np.int64) >> key_shift]
                    if L == 4:
                        low4 += (count < t4).astype(np.int32)
                    if L == QL:
                        own = count.astype(np.int64)
                    keep = (count >= c_lo) & (count < c_hi)
                    row_key.append(key[keep])
                    row_q.append(qids[keep])
                    row_is4.append(np.full(int(keep.sum()), L == 4, dtype=bool))
            group = np.where(own > 0.2 * sampled, 2, np.where(own > 0.01 * sampled, 1, 0))
            q_count.append(own)
            q_low4.append(low4)
            q_cell.append(group + 3 * ql_index)
            offset += nq

    exact = np.zeros(0, dtype=np.uint32)
    listed = np.zeros(0, dtype=np.uint32)
    if offset and row_key:
        keys_all = np.concatenate(row_key)
        if len(keys_all):
            own = np.concatenate(q_count).astype(np.float64) / sampled
            low4 = np.concatenate(q_low4)
            cell = np.concatenate(q_cell).astype(np.int64)
            cell_size = np.bincount(cell, minlength=9).astype(np.float64)
            cell_size[cell_size == 0] = 1.0
            weight = 1.0 / cell_size[cell]
            weight[cell % 3 == 0] *= 2.0
            norm = weight / (1.0 - np.minimum(own, 0.97))
            cur = np.maximum(np.power(PHI, low4.astype(np.float64)), own)
            max_keys = RESERVE * PARTITIONS // 4
            max_list = max(0, max_keys - d_target - len(stop))
            exact, listed, listed4 = _select(
                keys_all, np.concatenate(row_q), np.concatenate(row_is4), cur, norm,
                counter, sampled, t4, d_target, capacity, max_list)
            stop = np.setdiff1d(stop, listed4)

    exact = np.unique(exact).astype("<u4")
    listed = np.unique(listed).astype("<u4")
    stop = np.unique(stop).astype("<u4")
    header = np.array([len(exact), len(listed), len(stop)], dtype="<u4")
    body = header.tobytes() + exact.tobytes() + listed.tobytes() + stop.tobytes()
    return hashlib.blake2b(body, digest_size=16).digest() + body


class _State:
    pass


_STATE = None
_STATE_BYTES = None
_QUERY_CACHE = {}


def _state(shared: bytes):
    global _STATE, _STATE_BYTES, _QUERY_CACHE
    if shared is _STATE_BYTES:
        return _STATE
    if _STATE_BYTES is not None and len(shared) == len(_STATE_BYTES) and shared[:16] == _STATE_BYTES[:16]:
        _STATE_BYTES = shared
        return _STATE
    st = _State()
    if len(shared) >= 28:
        ne, nl, ns = np.frombuffer(shared, dtype="<u4", count=3, offset=16).tolist()
        st.exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=28).astype(np.uint32)
        st.listed = np.frombuffer(shared, dtype="<u4", count=nl, offset=28 + 4 * ne).astype(np.uint32)
        st.stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=28 + 4 * (ne + nl)).astype(np.uint32)
    else:
        st.exact = np.zeros(0, dtype=np.uint32)
        st.listed = np.zeros(0, dtype=np.uint32)
        st.stop = np.zeros(0, dtype=np.uint32)
    st.total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    st.d = len(st.exact)
    st.m = st.total - st.d
    table = np.zeros(1 << 22, dtype=bool)
    table[st.exact.astype(np.int64) >> 10] = True
    table[st.listed.astype(np.int64) >> 10] = True
    st.table = table
    st.exact_map = None
    st.listed_set = None
    st.stop_set = None
    _STATE = st
    _STATE_BYTES = shared
    _QUERY_CACHE = {}
    return st


def _lookup(arr: np.ndarray, keys: np.ndarray):
    """(found mask, index) of keys in the sorted array arr."""
    if len(arr) == 0 or len(keys) == 0:
        return np.zeros(len(keys), dtype=bool), np.zeros(len(keys), dtype=np.int64)
    idx = np.searchsorted(arr, keys)
    idx[idx == len(arr)] = 0
    return arr[idx] == keys, idx


def build(text: bytes, shared: bytes) -> bytes:
    st = _state(shared)
    bits = np.zeros(st.total, dtype=bool)
    buf = _bytes_of(text)
    n = len(buf)
    w = _words(buf)
    m = np.uint64(st.m)
    for L in LENGTHS:
        h = _grams(w, n, L)
        if len(h) == 0:
            continue
        if L == 4:
            h = np.unique(h)
            key = (h >> S32).astype(np.uint32)
            in_exact, idx = _lookup(st.exact, key)
            bits[idx[in_exact]] = True
            in_stop, _ = _lookup(st.stop, key)
            into_bloom = h[~in_exact & ~in_stop]
        else:
            key = (h >> S32).astype(np.uint32)
            hit = st.table[key.astype(np.int64) >> 10]
            cand = h[hit]
            cand_key = key[hit]
            in_exact, idx = _lookup(st.exact, cand_key)
            bits[idx[in_exact]] = True
            in_list, _ = _lookup(st.listed, cand_key)
            into_bloom = cand[in_list & ~in_exact]
        if len(into_bloom):
            positions = ((into_bloom & LOW32) * m) >> S32
            bits[positions.astype(np.int64) + st.d] = True
    return np.packbits(bits, bitorder="little").tobytes()


def _compile(query: bytes, st):
    if st.exact_map is None:
        st.exact_map = {k: i for i, k in enumerate(st.exact.tolist())}
        st.listed_set = frozenset(st.listed.tolist())
        st.stop_set = frozenset(st.stop.tolist())
    exact_map, listed_set, stop_set = st.exact_map, st.listed_set, st.stop_set
    d, m = st.d, st.m
    seen = set()
    tests = []
    size = len(query)
    for L in reversed(LENGTHS):  # longest (most selective) grams first
        for i in range(size - L + 1):
            h = _hash_gram(query[i:i + L], L)
            key = h >> 32
            position = exact_map.get(key)
            if position is None:
                if L == 4:
                    if key in stop_set:
                        continue
                elif key not in listed_set:
                    continue
                position = d + (((h & 0xFFFFFFFF) * m) >> 32)
            if position not in seen:
                seen.add(position)
                tests.append((position >> 3, 1 << (position & 7)))
    return tuple(tests)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared is not _STATE_BYTES:
        _state(shared)
    tests = _QUERY_CACHE.get(query)
    if tests is None:
        tests = _compile(query, _STATE)
        _QUERY_CACHE[query] = tests
    for index, mask in tests:
        if not summary[index] & mask:
            return False
    return True
# EVOLVE-BLOCK-END
