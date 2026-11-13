import numpy as np, sys
sys.path.insert(0,'.')
from summary import codes
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
S=range(0,6926,20); nS=len(S)
for L in (6,10,16):
    us=[]; 
    for k in S:
        u,c=np.unique(codes(np.asarray(mm[offs[k]:offs[k+1]]),L),return_counts=True); us.append((u,c))
    allu=np.concatenate([u for u,c in us]); allc=np.concatenate([c for u,c in us])
    o=np.argsort(allu,kind='stable'); allu=allu[o]; allc=allc[o]
    st=np.flatnonzero(np.concatenate(([True],allu[1:]!=allu[:-1])))
    df=np.diff(np.concatenate((st,[len(allu)])))/nS; occ=np.add.reduceat(allc,st)
    for name,lo,hi in (('med',.01,.2),('com',.2,1.1)):
        m=(df>lo)&(df<=hi)
        print(L,name,' '.join('g%.2f:%.3f'%(g,1-(df[m]*(occ[m]**(1-g)*df[m]**g)).sum()/(occ[m]**(1-g)*df[m]**g).sum()) for g in (0,.25,.5,.75,1,1.5)))
