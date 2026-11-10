exec(open('cmp2.py').read().split("base4=")[0])
res=[]
for h4 in [0.5,0.7]:
  for six in [(0.35,0.5,1),(0.2,0.5,0.5),(0.35,0.7,0.5),(0.2,0.7,0.5),(0.2,0.5,1),(0.35,0.7,1),(0.2,0.7,0.25)]:
    for five in [None,(0.5,0.9,0.5),(0.35,0.5,0.5),(0.5,0.7,1)]:
        sp={4:[(0,0.003,1,2),(0.003,h4,1,1)],3:[(0,0.003,1,1)],6:[(six[0],six[1],six[2],1)]}
        if five: sp[5]=[(five[0],five[1],five[2],1)]
        v=[M_.score(*M_.cfg(band_spec(mk(sp))))[0] for M_ in (M1,M2)]
        res.append((np.mean(v),h4,six,five)); print(round(np.mean(v),4),h4,six,five,flush=True)
res.sort(); print(res[-5:])
