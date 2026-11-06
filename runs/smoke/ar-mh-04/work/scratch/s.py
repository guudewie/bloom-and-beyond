import glob,pyarrow.parquet as pq,numpy as np
f=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))[0]
t=pq.read_table(f).to_pandas()
for pid,g in list(t.groupby('partition_id'))[:3]:
    b="\n".join(g.text).encode()
    a=np.frombuffer(b,np.uint8).astype(np.uint64)
    for n in (4,5,6,8):
        c=np.zeros(len(a)-n+1,np.uint64)
        for j in range(n): c=c*np.uint64(1000003)+a[j:len(a)-n+1+j]
        print(len(b),n,len(np.unique(c)))
