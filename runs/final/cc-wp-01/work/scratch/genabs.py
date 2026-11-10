import sys,random,pickle; sys.path.insert(0,'scratch')
from common import *
rng=random.Random(7)
ALL=bytes(np.fromfile('scratch/all.bin',dtype=np.uint8))
EV=set(range(0,6926,7)); others=[i for i in range(6926) if i not in EV]
out={}
for L in (6,10,16):
    got=[]; tries=0
    while len(got)<200:
        tries+=1
        s_=rng.choice(others); a,b=offs[s_],offs[s_+1]
        st=rng.randrange(a,b-L)
        while (ALL[st]&0xC0)==0x80: st+=1
        q=ALL[st:st+L]
        if st+L>=b or (ALL[st+L]&0xC0)==0x80 or 0 in q: continue
        ok=True; pos=ALL.find(q)
        while pos!=-1:
            if not (a<=pos<b): ok=False; break
            pos=ALL.find(q,pos+1)
        if ok: got.append(q)
    out[L]=got; print(L,tries,got[:10],flush=True)
pickle.dump(out,open('scratch/abs2.pkl','wb'))
