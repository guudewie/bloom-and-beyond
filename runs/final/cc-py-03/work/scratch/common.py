import numpy as np
offs=np.load('/__modal/volumes/vo-k1CUhJtvLOfQkbk7AYQQoY/final/cc-py-03/work/scratch/offs.npy')
mm=np.memmap('/__modal/volumes/vo-k1CUhJtvLOfQkbk7AYQQoY/final/cc-py-03/work/scratch/all.bin',dtype=np.uint8,mode='r')
def part(i): return bytes(mm[offs[i]:offs[i+1]])
def grams(buf,n):
    w=len(buf)-n+1
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
M_=np.uint64(0x9E3779B97F4A7C15)
def hgrams(buf,n):
    w=len(buf)-n+1
    h=np.zeros(w,dtype=np.uint64)
    for j in range(n):
        h=(h*np.uint64(1099511628211)) ^ buf[j:j+w].astype(np.uint64)
        h=h*M_
    return h
