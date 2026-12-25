from pathlib import Path
import os, sys, math, json, itertools, concurrent.futures
for v in ['OPENBLAS','OMP','MKL','VECLIB_MAXIMUM','NUMEXPR']:
    os.environ[v+'_NUM_THREADS']='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'dimension_20261225'))
import study as s
import numpy as np
root=here.parents[2]/'Research_Articles/01_Encoding_Evaluation/geometry_20261225'
protocol=root.parent/'protocols/GEOMETRY_20261225.md'
ids=range(261225101,261225117)
jobs=list(itertools.product(ids,range(4),s.OPTIMIZERS))
layouts={'scalar':1,'keys':12,'grid':12,'shear':12}
def rank(x):
    y=x[:12].copy()
    if y[0] not in (0,.25,.5,.75,1):
        y[1]=(y[1]+.25*math.sin(4*math.pi*y[0]))%1
    return s.grid_rank(y,s.RADICES[12])
def specs(pid,rep):
    t=s.initial_tuple(pid,rep)
    r=s.lexicographic_rank(t,12)
    start={'scalar':s.grid_start(r,s.RADICES[1]),'keys':s.ordinary_key_vector(t,pid,rep),'grid':s.grid_start(r,s.RADICES[12])}
    start['shear']=start['grid']
    lex=lambda i:s.lexicographic_unrank(i,12,6)
    dec={'scalar':lambda x:lex(s.grid_rank(x,s.RADICES[1])),
         'keys':lambda x:s.random_keys_decode(x[:12],6),
         'grid':lambda x:lex(s.grid_rank(x,s.RADICES[12])),
         'shear':lambda x:lex(rank(x))}
    for name,k in layouts.items():
        for d in ([1,12,23] if k==1 else [12,23]):
            x=np.pad(start[name],(0,d-k),constant_values=.5)
            assert tuple(dec[name](x))==t
            yield s.DecoderSpec(name+str(d),d,k,x,dec[name],name)
def task(job):
    pid,rep,opt=job
    f=root/'raw'/f'{pid}_{rep}_{opt}.json'
    instance=s.generate_instance(pid)
    t=s.initial_tuple(pid,rep)
    runs=[s.run_one(opt,z,instance,t,pid,rep,np.empty(0)) for z in specs(pid,rep)]
    f.with_suffix('.tmp').write_text(json.dumps(runs,allow_nan=False))
    f.with_suffix('.tmp').replace(f)
    return f.name
def precheck():
    assert s.sha256(protocol)=='f90f9120890930ba89a932652b4542ccdc03883f9964a206a08a4ee2a3be5a40'
    for pid in ids:
        for rep in range(4):
            a=list(specs(pid,rep))
            for z in a:
                x=z.initial.copy()
                x[z.active_coordinates:]=.123
                assert tuple(z.decode(x))==s.initial_tuple(pid,rep)
            for i in (5,6): assert np.array_equal(a[i].initial,a[i+2].initial)
    x=np.random.default_rng(261225).random((65536,12))
    y=x.copy()
    y[:,0]+=1/32
    keep=(x[:,0]*2).astype(int)==(y[:,0]*2).astype(int)
    stats={'points':int(keep.sum())}
    for name,fun in [('grid',lambda v:s.grid_rank(v,s.RADICES[12])),('shear',rank)]:
        stats[name]=sum(fun(i)!=fun(j) for i,j in zip(x[keep],y[keep]))
    assert stats['grid']==0 and stats['shear']>0
    stats['hashes']={str(p.name):s.sha256(p) for p in [protocol,Path(__file__),Path(s.__file__),Path(s.existing.__file__)]}
    stats['python']=sys.version
    return stats
if __name__=='__main__':
    if len(sys.argv)>1: root=Path(sys.argv[1]).resolve()
    stats=precheck()
    print(stats,flush=True)
    (root/'raw').mkdir(parents=True)
    (root/'preflight.json').write_text(json.dumps(stats,indent=2))
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i,f in enumerate(pool.map(task,jobs)): print(i+1,f,flush=True)
