import sys, pickle; sys.path.insert(0,'scratch')
from common import *
corpus_ids,Q,cell,T=pickle.load(open('scratch/truth.pkl','rb'))
sub=list(range(0,len(corpus_ids),6)); 
DF6=np.load('/tmp/df6.npz')
def mixh(c): 
    c=c*np.uint64(0x9E3779B97F4A7C15); return c^(c>>np.uint64(29))
def anchors(a,G,w):
    c=grams(a,G); 
    if len(c)<w: return np.zeros(0,np.uint64)
    h=mixh(c)
    from numpy.lib.stride_tricks import sliding_window_view
    win=sliding_window_view(h,w); am=win.argmin(1)+np.arange(len(win))
    return np.unique(c[am])
for G,w in ((6,5),(8,3),(6,3)):
    cnts=[]; sets=[]; sets4=[]
    for j in sub:
        a=parr(corpus_ids[j]); an=anchors(a,G,w); cnts.append(len(an)); sets.append(set(an.tolist())); sets4.append(set(np.unique(grams(a,4)).tolist()))
    print(G,w,'anchored distinct',np.mean(cnts))
    for L in (10,16):
        for g in ('medium','common','rare'):
            qi=[i for i,c in enumerate(cell) if c==(L,g)]
            sk=pot=0; sk4=0
            for i in qi:
                qa=np.frombuffer(Q[i],np.uint8); an=set(anchors(qa,G,w).tolist()); g4=set(grams(qa,4).tolist())
                for jj,j in enumerate(sub):
                    if T[i,j]: continue
                    pot+=1; a4= not g4<=sets4[jj]; sk4+=a4; sk+= a4 or (not an<=sets[jj])
            print('  ',L,g,'4g',round(sk4/pot,3),'4g+anch',round(sk/pot,3))
