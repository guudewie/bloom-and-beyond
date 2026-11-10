import sys,importlib.util,json,os; sys.path.insert(0,'scratch')
from common import *
prog=sys.argv[1]; cfg=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
spec=importlib.util.spec_from_file_location('m',prog); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for k,v in cfg.items():
    if k=='THETA': v={int(a):b for a,b in v.items()}
    setattr(m,k,v)
N=693
dfs=[(np.load(f'scratch/df{n}_g.npy'),np.load(f'scratch/df{n}_c.npy')/N) for n in m.LENS]
levels=m.select_levels(dfs); kids=m._children(levels); st=m.cond_stats_init(levels)
for i in range(5,6926,70): m.cond_stats_add(st,levels,kids,np.frombuffer(part(i),dtype=np.uint8))
shared=m.make_shared(levels,st)
# per level bits: rebuild with instrumentation
nb=len(m.BAND_EDGES)-1
tot=np.zeros((len(levels),nb)); c4s=[]
for i in range(0,6926,350):
    s=m.build(part(i),shared)
    info=m._parse(shared)
    for h in range(len(levels)*nb):
        v=int.from_bytes(s[4*h:4*h+3],'little'); k=s[4*h+3]
        tot[h//nb,h%nb]+= (v&m.UNKNOWN)*(k+1)  # approx (excl. unary overflow)
    hl=4*len(levels)*nb
    c4s.append((int.from_bytes(s[hl:hl+2],'little'), len(s)-hl-3-int.from_bytes(s[hl:hl+2],'little'), s[hl+2]))
tot/=len(c4s)
for li in range(len(levels)): print(m.LENS[li], len(levels[li]), 'approx bits', int(tot[li].sum()), [int(x) for x in tot[li]])
print('exact bytes, bloom bytes, k', np.mean(c4s,0))
