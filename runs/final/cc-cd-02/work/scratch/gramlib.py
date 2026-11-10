import numpy as np
M1=np.uint64(0x9E3779B97F4A7C15); M2=np.uint64(0xC2B2AE3D27D4EB4F)
def codes(arr,n):
    """little-endian code of n-grams, n<=8"""
    w=len(arr)-n+1
    if w<=0: return np.zeros(0,np.uint64)
    c=np.zeros(w,np.uint64); a=arr.astype(np.uint64)
    for j in range(n): c|=a[j:j+w]<<np.uint64(8*j)
    return c
def h32(arr,n):
    with np.errstate(over='ignore'):
        if n<=8:
            c=codes(arr,n)
            return ((c*M1+np.uint64(n)*M2)>>np.uint64(32)).astype(np.uint32)
        w=len(arr)-n+1
        c1=codes(arr[:len(arr)-(n-8)],8); c2=codes(arr[8:],n-8)
        return (((c1*M1)^(c2*M2)+np.uint64(n))*M1>>np.uint64(32)).astype(np.uint32)
