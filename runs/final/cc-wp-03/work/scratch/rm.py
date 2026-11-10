exec(open('xorm.py').read().split("cur={4:")[0])
res=[]
for ovh in [1.23,1.06]:
  for h4 in [0.5,0.7]:
    for six in [(0.35,0.7),(0.2,0.7),(0.35,0.9)]:
      for r4 in [2,3]:
        sp={4:[(0,0.003,1,r4),(0.003,h4,1,1)],3:[(0,0.003,1,1)],6:[(six[0],six[1],1,1)]}
        v=[xscore(M_,*M_.cfg(band_spec(mk(sp))),ovh=ovh) for M_ in (M1,M2)]
        print(ovh,h4,six,r4,round(np.mean([x[0] for x in v]),4),'sc %.2f'%v[0][1],flush=True)
