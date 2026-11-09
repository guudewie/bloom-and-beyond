import pyarrow.parquet as pq, glob
def partitions():
    for f in sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet')):
        t=pq.read_table(f,columns=['partition_id','text'])
        pid=t.column('partition_id').to_pylist(); tx=t.column('text').to_pylist()
        cur=None; buf=[]
        for p,s in zip(pid,tx):
            if p!=cur:
                if buf: yield '\n'.join(buf).encode()
                cur=p; buf=[]
            buf.append(s)
        if buf: yield '\n'.join(buf).encode()
