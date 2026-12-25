from run import s, np, root, jobs, specs, ids, json, sys, Path
import csv,itertools
if len(sys.argv)>1: root=Path(sys.argv[1]).resolve()
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check(row):
    x=np.array(row['best_physical_tuple'])
    assert len(x)==len(set(x))==6 and min(x)>=0 and max(x)<12
    value=(nodes[x].mean()+edges[x[:-1],x[1:]].mean())/2
    assert abs(value-row['best_value'])<1e-14
    assert row['valid_objective_calls']==row['proposals'] and not row['invalid_decoder_proposals']
    assert row['run_id']==key
observed={}
for pid,rep,opt in jobs:
    data=json.loads((root/'raw'/f'{pid}_{rep}_{opt}.json').read_text())
    inst=s.generate_instance(pid)
    nodes,edges=np.array(inst.node_values),np.array(inst.edge_values)
    for z,(r,trace) in zip(specs(pid,rep),data,strict=True):
        key=f'{pid}-{rep}-{opt}-{z.method}'
        assert r['dimension']==z.dimension and r['proposals']==5000 and not r['failure_status']
        assert tuple(r['initial_decoded_physical_tuple'])==s.initial_tuple(pid,rep)
        assert tuple(t['proposals'] for t in trace)==tuple(s.CHECKPOINTS)
        assert max(np.diff([t['best_value'] for t in trace]))<=0
        assert trace[-1]['best_value']==r['best_value']
        for row in [r]+trace: check(row)
        observed[opt,z.method,pid,rep]=r['best_value']
assert len(observed)==2592
cells=[a+b for a in 'SPK' for b in 'NFH']
paths=[]
for opt in s.OPTIMIZERS:
    for pid in ids:
        paths.append(dict(optimizer=opt,path=pid,**{c:np.mean([observed[opt,c,pid,j] for j in range(4)]) for c in cells}))
save('paths.csv',paths)
draws=np.random.default_rng(261227).integers(24,size=(20000,24))
def averages(v):
    return v.mean(),v[draws].mean(axis=1),(v.sum()-v)/23
def summary(v,boot,loo):
    low,high=np.percentile(boot,[2.5,97.5])
    return dict(estimate=v,low=low,high=high,omit_min=loo.min(),omit_max=loo.max())
out=[]; means=[]; sensitivity=[]
for opt in ['pooled',*s.OPTIMIZERS]:
    x={c:np.array([np.mean([a[c] for a in paths if a['path']==pid and (opt=='pooled' or a['optimizer']==opt)]) for pid in ids]) for c in cells}
    means.append(dict(optimizer=opt,**{k:v.mean() for k,v in x.items()}))
    total=x['SN']-x['KN']
    t,b,l=averages(total)
    ok=np.percentile(b,2.5)>0 and min(l)>0 and np.all(b!=0)
    out.append(dict(optimizer=opt,reference='both',route='all',component='total',unit='cost',**summary(t,b,l)))
    saved={}
    for ref in 'FH':
        sr,pr,kr=[x[k+ref] for k in 'SPK']
        d1=x['SN']-x['PN']
        d2=sr-pr
        g=pr-kr
        a1=(kr-x['KN'])-(pr-x['PN'])
        a2=(kr-x['KN'])-(sr-x['SN'])
        for route,d,a in [('average',(d1+d2)/2,(a1+a2)/2),('pad_first',d1,a1),('shuffle_first',d2,a2)]:
            assert np.max(abs(total-d-g-a))<1e-12
            for k,v in zip(['dimension','geometry','assignment'],[d,g,a]):
                head=dict(optimizer=opt,reference=ref,route=route,component=k)
                m,u,o=averages(v)
                out.append(dict(**head,unit='cost',**summary(m,u,o)))
                if ok:
                    pct=(100*m/t,100*u/b,100*o/l)
                    out.append(dict(**head,unit='percent',**summary(*pct)))
                    if route=='average':saved[ref,k]=pct
    if ok:
        for k in ('dimension','geometry','assignment'):
            sensitivity.append(dict(optimizer=opt,component=k,**summary(*[v-u for v,u in zip(saved['H',k],saved['F',k])])))
save('contributions.csv',out)
save('means.csv',means)
if sensitivity:save('reference_change_pp.csv',sensitivity)
print('Verified 2592 runs and 15552 checkpoints.')
for r in out:
    if r['component']=='total' or (r['unit']=='percent' and (r['route']=='average' or r['optimizer']=='pooled')):
        print(*[r[k] for k in ['optimizer','reference','route','component']],*[round(r[k],5 if r['unit']=='cost' else 2) for k in ['estimate','low','high','omit_min','omit_max']])
