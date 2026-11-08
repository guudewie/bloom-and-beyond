import pyarrow.parquet as pq, numpy as np, glob
D='/data/wikipedia/partitions_250kb/military_history_train'
def dump():
    parts={}
    order=[]
    for f in sorted(glob.glob(D+'/*.parquet')):
        t=pq.read_table(f,columns=['partition_id','text'])
        pid=t.column('partition_id').to_pylist(); tx=t.column('text').to_pylist()
        for p,s in zip(pid,tx):
            if p not in parts: parts[p]=[]; order.append(p)
            parts[p].append(s)
    blobs=[ '\n'.join(parts[p]).encode() for p in order]
    off=np.cumsum([0]+[len(b) for b in blobs])
    open('scratch/all.bin','wb').write(b''.join(blobs)); np.save('scratch/off.npy',off); np.save('scratch/pids.npy',np.array(order))
def load():
    off=np.load('scratch/off.npy'); data=open('scratch/all.bin','rb').read()
    return [data[off[i]:off[i+1]] for i in range(len(off)-1)]
if __name__=='__main__': dump()
