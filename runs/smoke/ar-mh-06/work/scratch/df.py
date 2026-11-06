import glob,numpy as np,pyarrow.parquet as pq
f=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))
parts=[]
for x in f:
    t=pq.read_table(x).to_pandas()
    for pid,g in t.groupby('partition_id'): parts.append("\n".join(g.text).encode())
parts=parts[::12]
print(len(parts))
for n in (4,5,6):
    arrs=[]
    for p in parts:
        b=np.frombuffer(p,np.uint8); w=len(b)-n+1
        c=np.zeros(w,np.uint64)
        for j in range(n): c|=b[j:j+w].astype(np.uint64)<<np.uint64(8*j)
        arrs.append(np.unique(c))
    g,c=np.unique(np.concatenate(arrs),return_counts=True)
    for th in (0.01,0.05,0.2,0.5):
        print(n,th,(c>=th*len(parts)).sum())
