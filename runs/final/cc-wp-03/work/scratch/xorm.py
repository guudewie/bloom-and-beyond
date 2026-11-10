exec(open('cmp2.py').read().split("base4=")[0])
def xscore(M_,sv,rv,m=5290*8,ovh=1.23):
    cost=ovh*(M_.K@(sv*rv))           # bits needed per partition
    sc=np.minimum(1,m/np.maximum(cost,1))  # per-partition subsample
    se=sc[:,None]*sv[None,:]
    c=(1-se)+se*np.power(0.5,rv)[None,:]
    lc=np.log(np.maximum(c,1e-30))
    E=np.einsum('qpg,pg->qp',M_.Af,lc)
    sk=np.where(M_.NC,1-np.exp(E),0)
    r=np.array([sk[M_.cell==c].sum()/M_.NC[M_.cell==c].sum() for c in range(len(M_.keys))]); r[M_.ci]=0.95
    return r.mean(), sc.mean()
cur={4:[(0,0.003,1,2),(0.003,0.7,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}
print('bloom cur',[round(M_.score(*M_.cfg(band_spec(mk(cur))))[0],4) for M_ in (M1,M2)])
for nm,sp in [('cur',cur),('cur r1',{4:[(0,0.7,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}),
   ('4<.9',{4:[(0,0.003,1,2),(0.003,0.9,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}),
   ('+6 .2-.7',{4:[(0,0.003,1,2),(0.003,0.7,1,1)],3:[(0,0.003,1,1)],6:[(0.2,0.7,1,1)]}),
   ('4r2 to .2',{4:[(0,0.2,1,2),(0.2,0.7,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}),
   ]:
    print(nm,[tuple(round(x,4) for x in xscore(M_,*M_.cfg(band_spec(mk(sp))))) for M_ in (M1,M2)])
