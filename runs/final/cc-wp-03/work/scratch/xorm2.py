exec(open('xorm.py').read().split("cur={4:")[0])
res=[]
for r3 in [1,2]:
 for r4r in [1,2,3]:
  for rr in [0.003,0.01,0.03]:
   for h4 in [0.5,0.7,0.9]:
    for six in [None,(0.35,0.5),(0.35,0.7),(0.2,0.5)]:
        sp={4:[(0,rr,1,r4r),(rr,h4,1,1)],3:[(0,0.003,1,r3)]}
        if six: sp[6]=[(six[0],six[1],1,1)]
        v=[xscore(M_,*M_.cfg(band_spec(mk(sp))))[0] for M_ in (M1,M2)]
        res.append((round(np.mean(v),4),r3,r4r,rr,h4,six))
res.sort(); print(*res[-12:],sep='\n')
