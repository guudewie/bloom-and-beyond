import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import v4 as M
sh=open('scratch/sh7.bin','rb').read(); S=M.get_shared(sh)
L4=S.levels[0]; strs4=L4['strs']
# 3-gram vocab: all 3-grams with df>=T3 from sample
idx=list(range(0,9423,10)); tr=idx[::2]; te=idx[1::2]
def pres3(buf): return np.unique(M.hgrams(buf,3))
sets=[pres3(np.frombuffer(part(i),np.uint8)) for i in tr]
g,c=np.unique(np.concatenate(sets),return_counts=True)
for T3 in [0.2,0.4,0.6]:
    v3=g[c>=T3*len(tr)]
    A=np.frombuffer(b''.join(strs4),np.uint8).reshape(-1,4)
    pa=[np.searchsorted(v3,M._rowhash(A,o,3)) for o in (0,1)]
    ok=[(np.minimum(p,len(v3)-1)<len(v3)) & (v3[np.minimum(p,len(v3)-1)]==M._rowhash(A,o,3)) for o,p in zip((0,1),pa)]
    def feats(i):
        buf=np.frombuffer(part(i),np.uint8); h3=pres3(buf); k=np.minimum(np.searchsorted(h3,v3),len(h3)-1); x3=h3[k]==v3
        hu=np.unique(M.hgrams(buf,4)); x4=M.present_in(L4['hsorted'],L4['order'],hu)
        par=np.ones(len(strs4),bool)
        for o in (0,1):
            pp=np.minimum(pa[o],len(v3)-1); par&=np.where(ok[o],x3[pp],True)
        return x3,x4,par
    F=[feats(i) for i in tr]; X3=np.array([f[0] for f in F]); X4=np.array([f[1] for f in F]); PA=np.array([f[2] for f in F])
    p3=(X3.sum(0)+.5)/(len(F)+1); p4=(X4.sum(0)+.5)/(len(F)+1); pc=(X4.sum(0)+.5)/(PA.sum(0)+1)
    def H(x,p,mask=None):
        l=-np.where(x,np.log2(p),np.log2(1-p)); 
        return (l*mask).sum() if mask is not None else l.sum()
    a=b=0
    for i in te[:200]:
        x3,x4,par=feats(i); a+=H(x4,p4); b+=H(x3,p3)+H(x4,pc,par)
    print('T3',T3,'|v3|',len(v3),'4 alone',a/200,'3 + 4|3',b/200)
