import numpy as np, time
W = 64
MASK = (1 << W) - 1
C2 = 0xC2B2AE3D27D4EB4F

def mixv(k, salt):
    k = k ^ np.uint64(salt)
    k = k * np.uint64(0xFF51AFD7ED558CCD)
    k ^= k >> np.uint64(33)
    k = k * np.uint64(0xC4CEB9FE1A85EC53)
    k ^= k >> np.uint64(33)
    return k

def coef(h):
    c = mixv(h, 0x5851F42D4C957F2D) | np.uint64(1)
    return c

def ribbon_build(keys, m, salt):
    """homogeneous ribbon: returns bytes of m bits (m >= W)."""
    h = mixv(keys, salt)
    starts = (h % np.uint64(m - W + 1)).astype(np.int64)
    cs = coef(h)
    order = np.argsort(starts, kind='stable')
    starts = starts[order].tolist(); cs = cs[order].tolist()
    tab = [0] * m
    for s, c in zip(starts, cs):
        while True:
            t = tab[s]
            if t == 0:
                tab[s] = c
                break
            c ^= t
            if c == 0:
                break
            tz = (c & -c).bit_length() - 1
            c >>= tz
            s += tz
    # back substitution
    z = bytearray((m + 7) // 8 + 9)
    win = 0
    rnd = int(mixv(np.array([salt], dtype=np.uint64), 77)[0])
    for i in range(m - 1, -1, -1):
        t = tab[i]
        if t:
            b = ((t >> 1) & win).bit_count() & 1
        else:
            rnd = (rnd * 6364136223846793005 + 1442695040888963407) & MASK
            b = rnd >> 63
        win = ((win << 1) | b) & MASK
        if b:
            z[i >> 3] |= 1 << (i & 7)
    return bytes(z[:(m + 7) // 8])

def ribbon_query(z, m, key, salt):
    h = int(mixv(np.array([key], dtype=np.uint64), salt)[0])
    s = h % (m - W + 1)
    c = int(coef(np.array([h], dtype=np.uint64))[0])
    win = int.from_bytes(z[s >> 3:(s >> 3) + 9], 'little') >> (s & 7)
    return ((c & win).bit_count() & 1) == 0

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for n, m in ((20000, 21000), (20000, 20000), (20000, 26000)):
        keys = rng.integers(0, 2**63, n, dtype=np.uint64)
        t = time.time(); z = ribbon_build(keys, m, 123); t1 = time.time() - t
        ok = all(ribbon_query(z, m, int(k), 123) for k in keys[:2000])
        neg = rng.integers(0, 2**63, 5000, dtype=np.uint64)
        fp = np.mean([ribbon_query(z, m, int(k), 123) for k in neg])
        print(n, m, 'build', round(t1, 3), 'sound', ok, 'fp', fp)
