import numpy as np
offs=np.load('/tmp/offs.npy')
mm=np.memmap('/tmp/parts.bin',dtype=np.uint8,mode='r')
def part(i): return bytes(mm[offs[i]:offs[i+1]])
def parr(i): return np.asarray(mm[offs[i]:offs[i+1]])
NP=len(offs)-1
def grams(a,n):
    # hash of n-grams as uint64 (exact for n<=8)
    w=len(a)-n+1
    if n<=8:
        c=np.zeros(w,np.uint64)
        for j in range(n): c|=a[j:j+w].astype(np.uint64)<<np.uint64(8*j)
        return c
    h=np.zeros(w,np.uint64)
    for j in range(n): h=(h*np.uint64(0x100000001B3))^a[j:j+w].astype(np.uint64)
    return h
