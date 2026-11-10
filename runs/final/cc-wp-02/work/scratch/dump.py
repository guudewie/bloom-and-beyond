import pyarrow.parquet as pq, numpy as np
f=pq.ParquetFile('/data/wikipedia/partitions_250kb/evolution_wikipedia/part-00000.parquet')
t=f.read(columns=['partition_id','text'])
pid=t.column('partition_id').to_numpy()
texts=t.column('text').to_pylist()
out=open('scratch/all.bin','wb'); offs=[0]
cur=None; buf=[]
order=[]
def flush():
    b='\n'.join(buf).encode(); out.write(b); offs.append(offs[-1]+len(b)); order.append(cur)
for p,s in zip(pid,texts):
    if p!=cur:
        if cur is not None: flush()
        cur=p; buf=[]
    buf.append(s)
flush()
np.save('scratch/offs.npy',np.array(offs,dtype=np.int64)); print(len(order), order[:5], order[-3:], offs[-1])
