import pyarrow.parquet as pq, glob, numpy as np, time
t0=time.time()
fs=sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet'))
out=open('scratch/all.bin','wb'); offs=[0]; ids=[]
for f in fs:
    t=pq.read_table(f); pid=t.column('partition_id').to_pylist(); tx=t.column('text').to_pylist()
    cur=None; buf=[]
    def flush():
        if cur is None: return
        b='\n'.join(buf).encode(); out.write(b); offs.append(offs[-1]+len(b)); ids.append(cur)
    for p,x in zip(pid,tx):
        if p!=cur:
            flush(); cur=p; buf=[]
        buf.append(x)
    flush()
np.save('scratch/offs.npy',np.array(offs)); np.save('scratch/ids.npy',np.array(ids))
print(len(ids), len(set(ids)), offs[-1], time.time()-t0)
