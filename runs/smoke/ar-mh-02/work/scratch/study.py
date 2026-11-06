import glob, numpy as np, pyarrow.parquet as pq
files = sorted(glob.glob("/data/wikipedia/partitions_250kb/dev_military_history/*.parquet"))[:3]
for f in files:
    t = pq.read_table(f, columns=["text"]).column("text").to_pylist()
    data = "\n".join(t).encode("utf-8")
    buf = np.frombuffer(data, dtype=np.uint8)
    w = len(buf) - 3
    codes = buf[:w].astype(np.uint32) | (buf[1:w+1].astype(np.uint32) << 8) | (buf[2:w+2].astype(np.uint32) << 16) | (buf[3:w+3].astype(np.uint32) << 24)
    print(f.split("/")[-1], "bytes", len(data), "distinct4grams", len(np.unique(codes)), "rows", len(t))
