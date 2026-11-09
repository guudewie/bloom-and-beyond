import pyarrow.parquet as pq, glob
def partitions():
    for f in sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*.parquet')):
        t = pq.read_table(f).to_pandas() if False else pq.read_table(f)
        pid = t.column('partition_id').to_pylist(); txt = t.column('text').to_pylist()
        cur=None; buf=[]
        for p,x in zip(pid,txt):
            if p!=cur:
                if buf: yield cur,'\n'.join(buf).encode()
                cur=p; buf=[]
            buf.append(x)
        if buf: yield cur,'\n'.join(buf).encode()
