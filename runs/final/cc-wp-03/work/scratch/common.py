import numpy as np
ALL=np.memmap('/__modal/volumes/vo-d8njYd4ZWA4nBYIDbu7Y1H/final/cc-wp-03/work/scratch/all.bin',dtype=np.uint8,mode='r')
OFFS=np.load('/__modal/volumes/vo-d8njYd4ZWA4nBYIDbu7Y1H/final/cc-wp-03/work/scratch/offs.npy')
def part(i): return bytes(ALL[OFFS[i]:OFFS[i+1]])
def parr(i): return np.asarray(ALL[OFFS[i]:OFFS[i+1]])
def grams(buf,n):
    w=len(buf)-n+1
    h=np.zeros(w,dtype=np.uint64)
    if n<=8:
        for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    else:
        for j in range(n):
            h=h*np.uint64(0x100000001B3)+buf[j:j+w].astype(np.uint64)+np.uint64(1)
    return h
