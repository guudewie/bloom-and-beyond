import sys; sys.argv=['x','k1']; sys.path.insert(0,'scratch')
from sim import *
print('bins',[f'{e:.3f}' for e in edges]); print('ncnt',ncnt.round())
def run(name,eps):
    s,r=score(np.array(eps)); print(name,round(s,4),' '.join(f'{c[0]}{c[1][:3]}:{v:.3f}' for c,v in sorted(r.items())))
thr=11  # bins >= 0.5 exact... use 0.3-0.5 too
Bf=25000*1.0/1.06   # item-slots available
items=ncnt[:11]  # bins below 0.5 -> filter (approx 0.4)
tot=items.sum(); print('items',tot,'slots',Bf)
def mk(r2mask):
    # plane2 gets items in r2mask bins first, as many as slots allow
    e=np.zeros(nb); slots=Bf-tot
    for b in range(11): e[b]=0.5
    rem=slots
    for b in sorted(np.flatnonzero(r2mask)):
        take=min(rem,items[b]); frac=take/items[b] if items[b] else 0; e[b]=0.5-0.25*frac; rem-=take
    return e,rem
e,rem=mk(np.ones(11,bool)); 
# uniform
f=(Bf-tot)/tot; run('uniform',[0.5-0.25*f]*11+[0]*4)
for cut in [3,5,7,9]:
    m=np.zeros(11,bool); m[:cut]=True; e,rem=mk(m); e[:11]=np.where(m,e[:11],0.5)
    # leftover spread
    if rem>0: e[cut:11]=0.5-0.25*rem/items[cut:11].sum()
    run(f'rare-first<{edges[cut]:.3f}',e)
