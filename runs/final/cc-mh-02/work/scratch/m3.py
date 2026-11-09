from model import *
loadH()
import sys
def mk(D,B,alpha=1.0):
    # D: n -> (lo, hi, K)  top-K by o^alpha*(1-df) among lo<=df<hi
    thr={}
    for n,(lo,hi,K) in D.items():
        c,o=ST[n]; m=(c>=lo*L)&(c<hi*L); v=(o[m].astype(float)**alpha)*(1-c[m]/L)
        thr[n]=np.sort(v)[::-1][min(K,len(v))-1] if K<len(v) else -1
    def dr(n,c,o):
        c=np.asarray(c)
        if n not in D or o is None: return np.zeros(c.shape,bool)
        lo,hi,K=D[n]; return (c>=lo*L)&(c<hi*L)&((np.asarray(o,float)**alpha)*(1-c/L)>=thr[n])
    def br(n,c):
        c=np.asarray(c); return c<B.get(n,-1)*L
    return dr,br
for D,B in eval(sys.argv[1]):
    print(D,B); evaluate(*mk(D,B))
