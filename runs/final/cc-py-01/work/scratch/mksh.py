import sys,pickle; sys.path.insert(0,'scratch')
import importlib.util
spec=importlib.util.spec_from_file_location('prog',sys.argv[1]); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
full=pickle.load(open(sys.argv[2],'rb'))
th={int(k):(tuple(float(z) for z in v.split('/')) if '/' in v else float(v)) for k,v in (x.split(':') for x in sys.argv[4].split(','))}
import os
if os.environ.get('SKIP'): M.SKIP=tuple(float(x) for x in os.environ['SKIP'].split(','))
if os.environ.get('MIDBAND'): M.MIDBAND=tuple(float(x) for x in os.environ['MIDBAND'].split(','))
b=M.select(full,th); open(sys.argv[3],'wb').write(b); print('shared bytes',len(b))
