import numpy as np
M=np.uint64(0x9E3779B97F4A7C15)
def pack(buf,off,n,W):
    c=np.zeros(W,dtype=np.uint64)
    for j in range(n):
        c|=buf[off+j:off+j+W].astype(np.uint64)<<np.uint64(8*j)
    return c
def ghash(data,L):
    buf=np.frombuffer(data,dtype=np.uint8)
    W=max(len(buf)-L+1,0)
    if L<=8:
        return pack(buf,0,L,W)
    h=np.zeros(W,dtype=np.uint64)
    for off in range(0,L,8):
        n=min(8,L-off)
        h=(h^pack(buf,off,n,W))*M
        h^=h>>np.uint64(29)
    return h
