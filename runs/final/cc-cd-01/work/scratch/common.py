import numpy as np, mmap
offs=np.load('scratch/offs.npy')
_f=open('scratch/all.bin','rb'); MM=mmap.mmap(_f.fileno(),0,access=mmap.ACCESS_READ)
def part(i): return MM[offs[i]:offs[i+1]]
