import sys, os, importlib
sys.path.insert(0,'scratch')
import numpy as np
import evalr
STATS={}
def stats():
    if not STATS:
        for n in (3,4,5,6,7,8):
            d=np.load(f'scratch/df{n}.npz'); STATS[n]=(d['h'],d['c']/9423)
    return STATS
def run(path, **params):
    m=evalr.load(path)
    for k,v in params.items(): setattr(m,k,v)
    shared=m.make_shared(stats())
    # evalr.run reloads module; emulate with params by patching loader
    orig=evalr.load
    evalr.load=lambda p: m
    try:
        r=evalr.run(path, shared=shared, verbose=False)
    finally:
        evalr.load=orig
    fit,sc,_=r
    print(params, f'fit={fit:.4f} shared={len(shared)}', ' '.join(f'{c[0]}/{c[1][:3]}={v:.3f}' for c,v in sorted(sc.items())), flush=True)
    return fit
XSTATS={}
def xstats():
    if not XSTATS:
        for n in (4,5,6,8):
            d=np.load(f'scratch/x{n}.npz'); XSTATS[n]=(d['u'],d['f'])
    return XSTATS
def xrun(path, **params):
    global STATS
    m=evalr.load(path)
    for k,v in params.items(): setattr(m,k,v)
    shared=m.make_shared(xstats())
    orig=evalr.load; evalr.load=lambda p: m
    try:
        import time; t=time.time()
        fit,sc,_=evalr.run(path, shared=shared, verbose=False)
    finally:
        evalr.load=orig
    print(params, f'fit={fit:.4f} shared={len(shared)} t={time.time()-t:.0f}s', ' '.join(f'{c[0]}/{c[1][:3]}={v:.3f}' for c,v in sorted(sc.items())), flush=True)
    return fit
