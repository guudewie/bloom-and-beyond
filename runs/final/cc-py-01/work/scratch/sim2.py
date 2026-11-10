import sys; sys.argv=['x','k1']; sys.path.insert(0,'scratch')
from sim import *
print('bins',[f'{e:.3f}' for e in edges])
def run(name,eps):
    s,r=score(np.array(eps)); print(name,round(s,4),' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in sorted(r.items())))
B=49500
for thr_bin in [9,10,11]:
    exact_cost=sum(Hbin[b] for b in range(thr_bin,nb))*1.06
    nf=ncnt[:thr_bin].sum(); bpi=(B-exact_cost)/nf
    print('thr',edges[thr_bin],'exactcost',exact_cost,'filter items',nf,'bits/item',bpi)
    e=np.zeros(nb); e[:thr_bin]=1-np.exp(-1/bpi); run(' k1',e)
    e[:thr_bin]=0.6185**bpi; run(' bloomopt',e)
    f1=min(1,max(0,(2*1.13-bpi)/1.13)); e[:thr_bin]=f1*0.5+(1-f1)*0.25 if bpi<2.26 else 0.25*(2**-((bpi-2.26)/1.13)); run(' fuse-mix-avg',e)
    e[:thr_bin]=2**-bpi; run(' ideal',e)
