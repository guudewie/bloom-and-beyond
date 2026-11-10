exec(open('cmp.py').read().split("for nm,d in [('cur'")[0])
BE=[0]+list(M1.B)+[1.01]
def mk(spec):  # spec {n: [(lo,hi,s,k),...]}
    d={}
    for n,rs in spec.items():
        l=[(0,1)]*10
        for lo,hi,s,k in rs:
            for b in range(10):
                if BE[b]>=lo-1e-9 and BE[b+1]<=hi+1e-9: l[b]=(s,k)
        d[n]=l
    return d
base4=[(0,0.003,1,2),(0.003,0.9,1,1)]
tests={'b':{4:base4,3:[(0,0.003,1,1)]}}
for lo,hi in [(0.35,0.5),(0.2,0.5),(0.35,0.7),(0.2,0.7),(0.5,0.7),(0.2,0.35),(0.35,0.9)]:
    for s in [0.5,1]:
        tests['6:%g-%g s%g'%(lo,hi,s)]={4:base4,3:[(0,0.003,1,1)],6:[(lo,hi,s,1)]}
for lo,hi in [(0.35,0.5),(0.2,0.5),(0.35,0.7)]:
    for n in [5,7]:
        tests['%d:%g-%g'%(n,lo,hi)]={4:base4,3:[(0,0.003,1,1)],n:[(lo,hi,1,1)]}
tests['4k2to.01']={4:[(0,0.01,1,2),(0.01,0.9,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}
tests['4k2to.03']={4:[(0,0.03,1,2),(0.03,0.9,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}
tests['4to.7']={4:[(0,0.003,1,2),(0.003,0.7,1,1)],3:[(0,0.003,1,1)],6:[(0.35,0.5,1,1)]}
for nm,sp in tests.items():
    print(nm,[round(M_.score(*M_.cfg(band_spec(mk(sp))))[0],4) for M_ in (M1,M2)],flush=True)
