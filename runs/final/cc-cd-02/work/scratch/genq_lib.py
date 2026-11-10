import numpy as np, time, pickle, random
P=np.uint64(0x100000001B3)
def lhash(arr,L):
    n=len(arr)-L+1
    if n<=0: return np.zeros(0,np.uint64)
    h=np.zeros(n,np.uint64)
    a=arr.astype(np.uint64)
    with np.errstate(over='ignore'):
        for j in range(L):
            h=h*P+a[j:j+n]+np.uint64(1)
    return h
def bhash(q):
    h=0
    for c in q: h=(h*0x100000001B3+c+1)&((1<<64)-1)
    return h
