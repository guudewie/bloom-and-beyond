import numpy as np
offs=np.load('scratch/offs.npy')
data=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
def part(i): return bytes(data[offs[i]:offs[i+1]])
def parr(i): return np.asarray(data[offs[i]:offs[i+1]])
NP=len(offs)-1
