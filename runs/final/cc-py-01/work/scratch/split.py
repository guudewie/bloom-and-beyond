import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sh=open(sys.argv[2],'rb').read(); S=M.get_shared(sh)
for L in S.levels: print(L['n'],len(L['strs']),np.bincount(L['bins'],minlength=9))
tot=np.zeros(len(S.levels)); nf=[]
for i in range(0,9423,500):
    buf=np.frombuffer(part(i),np.uint8); prev=None
    for li,L in enumerate(S.levels):
        hu=np.unique(M.hgrams(buf,L['n'])); pr=M.present_in(L['hsorted'],L['order'],hu); cm=M.coded_mask(S,li,prev)
        out=[]
        for b in range(len(M.EDGES)-1): M.encode_bin(pr[cm&(L['bins']==b)],out)
        tot[li]+=sum(len(o) for o in out); prev=pr&cm
    codes=np.unique(M.codes4(buf)); v=S.v4sorted; k=np.minimum(np.searchsorted(v,codes),len(v)-1); nf.append((v[k]!=codes).sum())
print('bits per level',tot/len(nf), 'sum',tot.sum()/len(nf),'filter items',np.mean(nf))
