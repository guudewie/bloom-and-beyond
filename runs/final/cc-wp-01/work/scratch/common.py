import numpy as np
data=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
offs=np.load('scratch/offs.npy')
def part(i): return bytes(data[offs[i]:offs[i+1]])
def codes(buf,n):
    buf=np.frombuffer(buf,dtype=np.uint8) if isinstance(buf,bytes) else buf
    w=max(len(buf)-n+1,0); c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
