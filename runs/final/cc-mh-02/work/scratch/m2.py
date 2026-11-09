from model import *
loadH()
def mk(D,B):
    def dr(n,c):
        c=np.asarray(c); lo,hi=D.get(n,(9,9)); return (c>=lo*L)&(c<hi*L)
    def br(n,c):
        c=np.asarray(c); return c<B.get(n,-1)*L
    return dr,br
import sys
for D,B in eval(sys.argv[1]):
    print(D,B); evaluate(*mk(D,B))
