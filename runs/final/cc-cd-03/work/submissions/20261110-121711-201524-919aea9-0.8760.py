import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 3          # train samples every STEP-th partition
N = 4
D = 16000         # dictionary grams with an exact bit each
STOP = 0.995      # grams in at least this share of sampled partitions are assumed present
RUN_CHARS = b" \t\n\r-=*#/0._~+|"   # max run length of each, one byte each
H = 0x9E3779B97F4A7C15
HEADER = len(RUN_CHARS) + 8 + 2      # runs, space indent mask (64 bits), tab indent mask (16 bits)


def codes_of(data, n=N):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    acc_g = np.zeros(0, np.uint64)
    acc_c = np.zeros(0, np.int64)
    pend = []
    seen = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        seen += 1
        pend.append(np.unique(codes_of(text)))
        if len(pend) == 100:
            g, c = np.unique(np.concatenate(pend), return_counts=True)
            pend = []
            g2, inv = np.unique(np.concatenate([acc_g, g]), return_inverse=True)
            c2 = np.zeros(len(g2), np.int64)
            np.add.at(c2, inv, np.concatenate([acc_c, c]))
            acc_g, acc_c = g2, c2
    if pend:
        g, c = np.unique(np.concatenate(pend), return_counts=True)
        g2, inv = np.unique(np.concatenate([acc_g, g]), return_inverse=True)
        c2 = np.zeros(len(g2), np.int64)
        np.add.at(c2, inv, np.concatenate([acc_c, c]))
        acc_g, acc_c = g2, c2
    stop_mask = acc_c >= math.ceil(STOP * seen)
    stop = acc_g[stop_mask]
    g, c = acc_g[~stop_mask], acc_c[~stop_mask]
    order = np.argsort(-c, kind="stable")[:D]
    dic = g[order]  # by df descending
    head = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


_CACHE = {}


def _parse(shared):
    r = _CACHE.get(shared)
    if r is None:
        ns, nd = np.frombuffer(shared[:8], dtype="<u4")
        stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
        dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4").astype(np.uint64)
        srt = np.argsort(dic)
        bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        bloom = bits - HEADER * 8 - len(dic)
        r = dict(stop=np.sort(stop), stopset=frozenset(stop.tolist()), dic_sorted=dic[srt], dic_rank=srt,
                 dicmap={int(x): k for k, x in enumerate(dic.tolist())}, bits=bits, bloom=bloom, nd=len(dic),
                 qcache={})
        _CACHE[shared] = r
    return r


def _isin(sorted_arr, x):
    if len(sorted_arr) == 0:
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


def build(text: bytes, shared: bytes) -> bytes:
    S = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    out = np.zeros(S["bits"], dtype=bool)
    header = bytearray(HEADER)
    # runs
    if len(buf):
        change = np.flatnonzero(np.diff(buf.astype(np.int16)) != 0)
        starts = np.concatenate([[0], change + 1])
        ends = np.concatenate([change + 1, [len(buf)]])
        lens = ends - starts
        vals = buf[starts]
        for k, ch in enumerate(RUN_CHARS):
            sel = lens[vals == ch]
            header[k] = min(int(sel.max()), 255) if len(sel) else 0
        # indentation: after '\n', run of spaces/tabs of exact length (followed by anything else or end)
        nl = np.flatnonzero(vals == 10)
        nxt = nl + 1
        nxt = nxt[nxt < len(vals)]
        # lines whose following run is not space -> indent 0
        smask = 0
        tmask = 0
        has_nl_tail = len(vals) and vals[-1] == 10
        for v, ln in ((vals[j], lens[j]) for j in nxt.tolist()):
            if v == 32:
                smask |= 1 << min(int(ln), 63)
            elif v == 9:
                tmask |= 1 << min(int(ln), 15)
            else:
                smask |= 1
                tmask |= 1
        # newline run of length>1 means empty lines: indent 0
        if (lens[nl] > 1).any() or has_nl_tail:
            smask |= 1
            tmask |= 1
        header[len(RUN_CHARS):len(RUN_CHARS) + 8] = smask.to_bytes(8, "little")
        header[len(RUN_CHARS) + 8:HEADER] = tmask.to_bytes(2, "little")
    codes = np.unique(codes_of(text))
    codes = codes[~_isin(S["stop"], codes)]
    ind = _isin(S["dic_sorted"], codes)
    if ind.any():
        at = np.searchsorted(S["dic_sorted"], codes[ind])
        out[HEADER * 8 + S["dic_rank"][at]] = True
    rest = codes[~ind]
    pos = ((rest * np.uint64(H)) >> np.uint64(32)) % np.uint64(S["bloom"])
    out[HEADER * 8 + S["nd"] + pos.astype(np.int64)] = True
    b = np.packbits(out, bitorder="little")
    b[:HEADER] = np.frombuffer(bytes(header), np.uint8)
    return b.tobytes()


def _plan(query, S):
    checks_run = []
    # max runs of tracked chars
    i = 0
    L = len(query)
    runs = []
    while i < L:
        j = i
        while j < L and query[j] == query[i]:
            j += 1
        runs.append((i, j))
        i = j
    best = {}
    for a, b in runs:
        k = RUN_CHARS.find(query[a:a + 1])
        if k >= 0 and b - a >= 2:
            best[k] = max(best.get(k, 0), b - a)
    for k, ln in best.items():
        checks_run.append((k, ln))
    # indentation
    ind = []
    for a, b in runs:
        if a > 0 and query[a - 1] == 10 and query[a] in (32, 9):
            exact = b < L
            ln = b - a
            ind.append((query[a] == 9, ln, exact))
        elif a > 0 and query[a - 1] == 10 and query[a] != 10:
            ind.append((False, 0, True))
    masks = []
    for tab, ln, exact in ind:
        cap = 15 if tab else 63
        off = len(RUN_CHARS) + (8 if tab else 0)
        nb = 2 if tab else 8
        if exact and ln < cap:
            m = 1 << ln
        else:
            m = ((1 << (cap + 1)) - 1) ^ ((1 << min(ln, cap)) - 1)
        masks.append((off, nb, m))
    # grams
    dic_bits = []
    bloom_bits = []
    stopset = S["stopset"]
    dicmap = S["dicmap"]
    seen = set()
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stopset or code in seen:
            continue
        seen.add(code)
        r = dicmap.get(code)
        if r is not None:
            dic_bits.append((-r, HEADER * 8 + r))
        else:
            p = HEADER * 8 + S["nd"] + ((((code * H) % (1 << 64)) >> 32) % S["bloom"])
            bloom_bits.append(p)
    dic_bits.sort()
    bits = bloom_bits + [p for _, p in dic_bits]
    return checks_run, masks, [(p >> 3, 1 << (p & 7)) for p in bits]


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = _parse(shared)
    plan = S["qcache"].get(query)
    if plan is None:
        plan = _plan(query, S)
        S["qcache"][query] = plan
    runs, masks, bits = plan
    for byte, bit in bits:
        if not summary[byte] & bit:
            return False
    for k, ln in runs:
        v = summary[k]
        if v < ln and v != 255:
            return False
    for off, nb, m in masks:
        if not int.from_bytes(summary[off:off + nb], "little") & m:
            return False
    return True
