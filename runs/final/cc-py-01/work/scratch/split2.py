import sys,pickle; sys.path.insert(0,'scratch')
from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sh=open(sys.argv[2],'rb').read(); S=M.get_shared(sh)
nl=len(S.levels); tot=np.zeros(nl); ideal=np.zeros(nl); idealbin=np.zeros(nl); nf=[]; cnt=0
def H(p): p=np.clip(p,1e-6,1-1e-6); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
for i in range(0,9423,250):
    buf=np.frombuffer(part(i),np.uint8); prev=None; cnt+=1
    for li,L in enumerate(S.levels):
        hu=np.unique(M.hgrams(buf,L['n'])); pr=M.present_in(L['hsorted'],L['order'],hu); cm=M.coded_mask(S,li,prev)
        out=[]
        for b in range(len(M.EDGES)-1):
            x=pr[cm&(L['bins']==b)]; M.encode_bin(x,out)
            if len(x): idealbin[li]+=len(x)*H(x.mean())
        tot[li]+=sum(len(o) for o in out); prev=pr&cm
        p=L['df'][cm]; ideal[li]+=-np.where(pr[cm],np.log2(np.clip(p,1e-3,1)),np.log2(np.clip(1-p,1e-3,1))).sum()
    codes=np.unique(M.codes4(buf)); v=S.v4sorted; k=np.minimum(np.searchsorted(v,codes),len(v)-1); nf.append((v[k]!=codes).sum())
print('actual',(tot/cnt).round(),tot.sum()/cnt); print('ideal(pc)',(ideal/cnt).round(),ideal.sum()/cnt); print('bin-empirical',(idealbin/cnt).round(),idealbin.sum()/cnt); print('filter items',np.mean(nf))
