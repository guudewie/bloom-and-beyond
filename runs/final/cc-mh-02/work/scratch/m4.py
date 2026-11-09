from model import *
loadH()
import sys
for S in eval(sys.argv[1]):
    print(S); evaluate(lambda n,c,o: np.zeros(np.shape(c),bool), lambda n,c: (np.asarray(c)<S.get(n,-1)*L), total_bits=1e12)
