import numpy as np
offs=np.load('/__modal/volumes/vo-d4vMubYeknv08F3yQQ94UF/final/cc-py-01/work/scratch/offs.npy')
mm=np.memmap('/__modal/volumes/vo-d4vMubYeknv08F3yQQ94UF/final/cc-py-01/work/scratch/all.bin',dtype=np.uint8,mode='r')
def part(i): return bytes(mm[offs[i]:offs[i+1]])
def grams(buf,n):
    buf=np.frombuffer(buf,dtype=np.uint8) if isinstance(buf,bytes) else buf
    w=max(len(buf)-n+1,0); c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def hgrams(buf,n):
    """64-bit hash of every n-gram (any n)"""
    buf=np.frombuffer(buf,dtype=np.uint8) if isinstance(buf,bytes) else buf
    w=max(len(buf)-n+1,0); h=np.zeros(w,dtype=np.uint64)
    M=np.uint64(0x100000001B3)
    for j in range(n):
        h=(h*M) ^ buf[j:j+w].astype(np.uint64)
        h^=h>>np.uint64(29)
    return h
