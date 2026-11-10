# local proxy: corpus = every 9th partition (~1047); absent queries from other partitions
import sys, random, pickle; sys.path.insert(0,'scratch')
from common import *
random.seed(1)
corpus_ids=list(range(0,NP,9)); C=len(corpus_ids)
corpus=[part(i) for i in corpus_ids]
others=[i for i in range(NP) if i%9!=0]
def valid(s):
    try: s.decode('utf-8'); return b'\0' not in s
    except: return False
def df(q,cap):
    d=0
    for p in corpus:
        if q in p:
            d+=1
            if d>cap: return d
    return d
cells={}
want=100
for L in (6,10,16):
    for g in ('absent','rare','medium','common'): cells[(L,g)]=[]
def grp(d):
    f=d/C
    if d==0: return 'absent'
    if f<=0.01: return 'rare'
    if f<=0.2: return 'medium'
    return 'common'
tries=0
while any(len(v)<want for v in cells.values()):
    tries+=1
    L=random.choice((6,10,16))
    if random.random()<0.3:
        if len(cells[(L,'absent')])>=want: continue
        src=part(random.choice(others))
    else:
        src=corpus[random.randrange(C)]
    pos=random.randrange(len(src)-L); q=src[pos:pos+L]
    if not valid(q): continue
    open_=[g for g in ('absent','rare','medium','common') if len(cells[(L,g)])<want]
    if not open_: continue
    cap = 0 if open_==['absent'] else (int(0.01*C) if set(open_)<={'absent','rare'} else (int(0.2*C) if 'common' not in open_ else C))
    d=df(q,cap); g=grp(d)
    if len(cells[(L,g)])<want: cells[(L,g)].append((q,d))
    if tries%200==0: print(tries,{k:len(v) for k,v in cells.items()},flush=True)
pickle.dump((corpus_ids,cells),open('scratch/queries.pkl','wb'))
