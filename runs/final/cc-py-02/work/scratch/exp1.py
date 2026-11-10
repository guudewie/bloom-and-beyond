from sim import *
def mk(edges, ks):
    edges=np.array(edges); ks=np.array(ks)
    return lambda n,f: ks[np.searchsorted(edges,f,side='right')]
# classes: <e0, [e0,e1), ...
E=[0.003,0.02,0.1,0.3,0.6,0.9,0.99]
for ks in ([1,1,1,1,1,1,1,0],[2,2,1,1,1,1,1,0],[2,2,2,1,1,1,0,0],[1,1,1,1,1,1,0,0],[1,1,1,1,1,0,0,0],[2,2,2,2,1,1,0,0],[1,2,2,1,1,1,0,0],[1,1,2,2,1,1,0,0]):
    print(ks, run(mk(E,ks)),flush=True)
