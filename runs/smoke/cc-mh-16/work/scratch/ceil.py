# ceiling analysis: share of skippable pairs where query has an n-gram absent from partition
import numpy as np, pickle, time
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
D=pickle.load(open('scratch/queries.pkl','rb')); NP=len(offs)-1
M=np.uint64(0x9E3779B97F4A7C15)
def hashes(buf,L):
    w=len(buf)-L+1
    if w<=0: return np.zeros(0,dtype=np.uint64)
    h=np.zeros(w,dtype=np.uint64)
    for j in range(L): h=h*M+buf[j:j+w].astype(np.uint64)
    return h
S=np.arange(7,NP,35)
NS=(3,4,5,6,8,10,12)
res={}
for L in (6,10,16):
    qs=D['q'][L]; T=np.unpackbits(D['T'][L],axis=1)[:,:NP].astype(bool)
    df=T.mean(1); nreal=D['nreal']
    grp=np.where(df==0,0,np.where(df<=.01,1,np.where(df<=.2,2,3)))
    grp[nreal:]=np.where(df[nreal:]==0,4,-1)   # 4 = synthetic absent
    grp[:nreal][df[:nreal]==0]=-1
    for n in NS:
        if n>L: continue
        qa=np.stack([np.frombuffer(q,dtype=np.uint8) for q in qs])
        w=L-n+1; h=np.zeros((len(qs),w),dtype=np.uint64)
        for j in range(n): h=h*M+qa[:,j:j+w].astype(np.uint64)
        det=np.zeros((len(qs),len(S)),dtype=bool)
        for si,k in enumerate(S):
            ph=np.unique(hashes(np.asarray(mm[offs[k]:offs[k+1]]),n))
            det[:,si]=(~np.isin(h,ph)).any(1)
        Ts=T[:,S]
        for g in (4,1,2,3):
            m=grp==g
            share=[(det[i]&~Ts[i]).sum()/max((~Ts[i]).sum(),1) for i in np.where(m)[0] if (~Ts[i]).sum()>0]
            res[(L,g,n)]=np.mean(share)
    print(L,'counts',[(g,(grp==g).sum()) for g in (4,1,2,3)],'potential',[(g,1-df[grp==g].mean()) for g in (2,3)])
names={4:'absent',1:'rare',2:'medium',3:'common'}
for L in (6,10,16):
    for g in (4,1,2,3):
        print(L,names[g],' '.join('n%d:%.3f'%(n,res[(L,g,n)]) for n in NS if n<=L))
