import sys, importlib, ast
sys.path.insert(0,'scratch'); import evalp
modname=sys.argv[1]
for cfg in sys.argv[2:]:
    m=importlib.import_module(modname); m=importlib.reload(m)
    for k,v in ast.literal_eval(cfg).items(): setattr(m,k,v)
    print('CFG',cfg,flush=True)
    evalp.run(None,mod=m,npart=int(__import__('os').environ.get('NP','200')))
