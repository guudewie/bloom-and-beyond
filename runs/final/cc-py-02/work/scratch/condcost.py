from sim2 import *
# measure exact cost with and without eligibility for config 4:.25, 6:.6, 12:.6 (12 via hash -> need raw strings; use 8-grams instead as proxy)
cfg={4:0.25,6:0.6,8:0.6}
edges=np.array((0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99))
D={}
for n,t in cfg.items():
    g=DF[n]['g']; f=DF[n]['f']; s=f>=t; o=np.argsort(-f[s]); D[n]=(g[s][o],f[s][o])
def subcodes(codes,n,m,off):
    return (codes>>np.uint64(8*off)) & np.uint64((1<<(8*m))-1)
tot0=tot1=0
for pi in range(0,len(pids),4):
    pres={}
    for n,(dg,dfv) in D.items():
        c,_=pgrams(pi,n); pres[n]=np.isin(dg,c)
    for n,(dg,dfv) in D.items():
        elig=np.ones(len(dg),bool)
        for m in [k for k in D if k<n]:
            mg=D[m][0]; order=np.argsort(mg); ms=mg[order]
            for off in range(n-m+1):
                sc=subcodes(dg,n,m,off)
                at=np.minimum(np.searchsorted(ms,sc),len(ms)-1); inn=ms[at]==sc
                ok=np.ones(len(dg),bool); ok[inn]=pres[m][order[at[inn]]]
                elig&=ok
        b=bandsplit(dfv,edges)
        for bi in np.unique(b):
            s=b==bi; pr=pres[n][s]; pol=dfv[s].mean()>=0.5
            tot0+=rice_cost(np.nonzero(~pr if pol else pr)[0],s.sum())
            s2=s&elig; pr2=pres[n][s2]
            tot1+=rice_cost(np.nonzero(~pr2 if pol else pr2)[0],s2.sum())
        print(n, tot0, tot1)
