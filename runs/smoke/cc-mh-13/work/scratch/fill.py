import pickle,numpy as np,importlib.util
sel,qs,rows=pickle.load(open('scratch/data.pkl','rb'))
spec=importlib.util.spec_from_file_location('m','summary.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sh=m.train(iter(sel))
for p in sel[:5]:
    s=m.build(p,sh); print(np.unpackbits(np.frombuffer(s,dtype=np.uint8)).mean(), len(np.unique(m.codes_of(p))))
