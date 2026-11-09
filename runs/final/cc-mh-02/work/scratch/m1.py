from model import *
loadH()
no=lambda n,c: np.zeros(len(c),bool) if hasattr(c,'__len__') else False
# baseline-like: bloom 4-grams df<0.9
evaluate(lambda n,c: np.zeros(np.shape(c),bool), lambda n,c: (n==4)&(c<0.9*L)|np.zeros(np.shape(c),bool))
for th in [0.05,0.2,0.5]:
  evaluate(lambda n,c: np.zeros(np.shape(c),bool), lambda n,c: ((n==4)&(c<th*L))|np.zeros(np.shape(c),bool))
