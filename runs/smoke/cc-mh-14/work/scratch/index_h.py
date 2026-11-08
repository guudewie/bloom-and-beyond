import numpy as np
B = np.uint64(0x9E3779B97F4A7C15 | 1)
def hashes(b, n):
    a = np.frombuffer(b, np.uint8).astype(np.uint64); w = len(a) - n + 1
    h = np.zeros(w, np.uint64)
    for j in range(n): h = h * B + a[j:j + w] + np.uint64(1)
    return h
