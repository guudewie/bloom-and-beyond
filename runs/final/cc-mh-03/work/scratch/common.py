import numpy as np, pickle
M=np.uint64(0x9E3779B97F4A7C15)
def hcodes(t,n):
    b=np.frombuffer(t,np.uint8); w=len(b)-n+1
    h=np.zeros(w,np.uint64)
    for j in range(n):
        h=(h*np.uint64(1099511628211)) ^ b[j:j+w].astype(np.uint64)
        h^= h>>np.uint64(29)
    return h*M
def codes(t,n):
    b=np.frombuffer(t,np.uint8); w=len(b)-n+1
    c=np.zeros(w,np.uint64)
    for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
