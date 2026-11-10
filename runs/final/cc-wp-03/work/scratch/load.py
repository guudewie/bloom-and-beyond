exec(open('xorm.py').read().split("cur={4:")[0])
cur={4:[(0,0.003,1,2),(0.003,0.5,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.7,1,1)]}
s,k=M1.cfg(band_spec(mk(cur)))
cost=1.053*(M1.K@(s*k)); m=5290*8
print(np.percentile(cost/m,[0,5,10,25,50,75,90,95,100]).round(2))
