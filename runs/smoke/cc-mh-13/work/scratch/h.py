import pyarrow.parquet as pq,glob,random,pickle,numpy as np
fs=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))
parts=[]
import itertools
# partitions: group rows by partition_id
for f in fs:
    t=pq.read_table(f,columns=['partition_id','text']).to_pandas()
    for pid,g in t.groupby('partition_id',sort=False):
        parts.append('\n'.join(g.text).encode())
print(len(parts))
sel=parts[::7]
random.seed(1)
Q={}
def sub(L):
    while True:
        p=random.choice(sel); i=random.randrange(len(p)-L)
        q=p[i:i+L]
        try: q.decode()
        except: continue
        if b'\0' in q: continue
        return q
qs=[]
for L in (6,10,16):
    for k in range(250):
        q=sub(L)
        qs.append(q)
    for k in range(120):
        a=sub(L);b=sub(L);c=random.randrange(1,L)
        q=a[:c]+b[c:]
        try:q.decode()
        except:continue
        qs.append(q)
rows=[]
for q in qs:
    rows.append(np.array([q in p for p in sel]))
pickle.dump((sel,qs,rows),open('scratch/data.pkl','wb'))
