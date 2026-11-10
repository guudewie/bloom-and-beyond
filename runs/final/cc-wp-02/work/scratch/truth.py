import numpy as np, pickle
offs=np.load('scratch/offs.npy'); raw=open('scratch/all.bin','rb').read()
d=pickle.load(open('scratch/queries.pkl','rb'))
T=np.zeros((len(d['Q']),len(d['ev'])),bool)
texts=[raw[offs[i]:offs[i+1]] for i in d['ev']]
for qi,(L,g,q) in enumerate(d['Q']):
    T[qi]=[q in t for t in texts]
np.save('scratch/truth.npy',T)
