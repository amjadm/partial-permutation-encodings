from pathlib import Path
import os, sys, math, json, itertools, concurrent.futures
for v in ['OPENBLAS','OMP','MKL','VECLIB_MAXIMUM','NUMEXPR']:
    os.environ[v+'_NUM_THREADS']='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'dimension_20261225'))
import study as s
import numpy as np
base=here.parents[2]/'Research_Articles/01_Encoding_Evaluation'
root=base/'shares_20261225'
protocol=base/'protocols/SHARES_20261225.md'
ids=range(261225201,261225225)
jobs=list(itertools.product(ids,range(4),s.OPTIMIZERS))
def maps(pid,rep,r):
    b=s.M//12
    rng=np.random.default_rng(np.random.SeedSequence([261227,pid,rep,991]))
    h=rng.permuted(np.arange(s.M,dtype=np.uint32).reshape(12,b),axis=1).ravel()
    f=s.fixed_key_permutation(s.generate_permutation(pid,rep),r)
    h=s.fixed_key_permutation(h,r)
    assert np.all(h//b==np.arange(s.M)//b)
    for p in [f,h]:
        assert p[r]==r and len(np.bincount(p))==s.M and np.bincount(p).min()==1
    return {'N':None,'F':f,'H':h}
def specs(pid,rep):
    t=s.initial_tuple(pid,rep)
    r=s.lexicographic_rank(t,12)
    a=maps(pid,rep,r)
    starts={'S':s.grid_start(r,(s.M,)),'P':s.grid_start(r,(s.M,),True),'K':s.ordinary_key_vector(t,pid,rep)}
    for k,x in starts.items():
        for label,p in a.items():
            def decode(v,k=k,p=p):
                if k=='K':
                    z=s.random_keys_decode(v,6)
                    if p is None:return z
                    i=s.lexicographic_rank(z,12)
                else:i=s.grid_rank(v,(s.M,))
                return s.lexicographic_unrank(i if p is None else int(p[i]),12,6)
            assert tuple(decode(x))==t
            yield s.DecoderSpec(k+label,len(x),12 if k=='K' else 1,x.copy(),decode,label)
def task(item):
    dest,(pid,rep,opt)=item
    f=dest/'raw'/f'{pid}_{rep}_{opt}.json'
    inst=s.generate_instance(pid)
    t=s.initial_tuple(pid,rep)
    runs=[s.run_one(opt,z,inst,t,pid,rep,np.empty(0)) for z in specs(pid,rep)]
    f.with_suffix('.tmp').write_text(json.dumps(runs,allow_nan=False))
    f.with_suffix('.tmp').replace(f)
    return f.name
if __name__=='__main__':
    if len(sys.argv)>1:root=Path(sys.argv[1]).resolve()
    assert s.sha256(protocol)=='e647096627a9eeaacd7efc28a2aedbbec5da66be10ebc929ee0003b56f53a4b2'
    (root/'raw').mkdir(parents=True)
    meta={p.name:s.sha256(p) for p in [protocol,Path(__file__),Path(s.__file__),Path(s.existing.__file__)]}
    for pid in ids:
        for rep in range(4):
            t=s.initial_tuple(pid,rep)
            a=maps(pid,rep,s.lexicographic_rank(t,12))
            meta[f'{pid}_{rep}']=[s.array_sha256(a[k]) for k in 'FH']
            z=list(specs(pid,rep))
            assert len(z)==9
            for i in (0,3,6):
                assert all(np.array_equal(z[i].initial,v.initial) for v in z[i:i+3])
            for j in range(3):
                x=np.random.default_rng(pid+rep).random(12)
                assert z[j].decode(x[:1])==z[3+j].decode(x)
                rank=s.lexicographic_rank(s.random_keys_decode(x,6),12)
                assert tuple(z[j].decode([(rank+.5)/s.M]))==tuple(z[j+6].decode(x))
    (root/'preflight.json').write_text(json.dumps(meta,indent=2))
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i,f in enumerate(pool.map(task,[(root,j) for j in jobs])):print(i+1,f,flush=True)
