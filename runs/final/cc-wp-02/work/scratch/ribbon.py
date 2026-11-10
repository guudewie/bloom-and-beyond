import numpy as np, time, random
W = 64
MASK = (1 << W) - 1
def solve(starts, coefs, m, seed=0):
    piv = [0] * m
    for s, c in zip(starts, coefs):
        while True:
            p = piv[s]
            if p == 0:
                piv[s] = c
                break
            c ^= p
            if c == 0:
                break
            i = (c & -c).bit_length() - 1
            s += i
            c >>= i
    rnd = random.Random(seed)
    rb = rnd.getrandbits(m)
    bits = [0] * m
    win = 0
    for s in range(m - 1, -1, -1):
        win = (win << 1) & MASK
        p = piv[s]
        if p:
            b = (p & win).bit_count() & 1
        else:
            b = (rb >> s) & 1
        if b:
            win |= 1
            bits[s] = 1
    return np.packbits(np.array(bits, np.uint8), bitorder='little').tobytes()

def check(Z, s, c):
    x = (int.from_bytes(Z[s >> 3:(s >> 3) + 9], 'little') >> (s & 7)) & MASK
    return ((x & c).bit_count() & 1) == 0

if __name__ == '__main__':
    m = 25000
    for load in (0.97, 1.02, 1.1, 1.3):
        n = int(m * load)
        rng = np.random.default_rng(1)
        st = rng.integers(0, m - 64, n).tolist()
        cf = (rng.integers(0, 2**63, n, dtype=np.int64).astype(np.uint64) * np.uint64(2) | np.uint64(1)).tolist()
        t = time.time(); Z = solve(st, cf, m); dt = time.time() - t
        ok = all(check(Z, s, c) for s, c in zip(st, cf))
        st2 = rng.integers(0, m - 64, 20000).tolist(); cf2 = (rng.integers(0, 2**63, 20000, dtype=np.int64).astype(np.uint64) * np.uint64(2) | np.uint64(1)).tolist()
        fp = np.mean([check(Z, s, c) for s, c in zip(st2, cf2)])
        print(load, 'time %.3f' % dt, ok, 'fp %.3f' % fp)
