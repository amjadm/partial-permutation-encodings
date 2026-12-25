from run import s, np, root, jobs, specs, ids, layouts, json, sys, Path
from audit import signflip_independent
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
assert len(observed)==1728
signs=np.array(list(itertools.product([-1.,1.],repeat=16)))
draws=np.random.default_rng(261226).integers(16,size=(10000,16))
rows=[];paths=[];means=[]
for opt in s.OPTIMIZERS:
    cells={}
    for z in specs(ids[0],0):
        vals=np.array([[observed[opt,z.method,p,r] for r in range(4)] for p in ids]).mean(axis=1)
        cells[z.method]=vals
        means.append(dict(optimizer=opt,cell=z.method,mean=vals.mean()))
        paths.extend(dict(optimizer=opt,cell=z.method,path=p,cost=v) for p,v in zip(ids,vals))
    def add(label,v,primary=True):
        lo,hi=np.percentile(v[draws].mean(axis=1),[2.5,97.5])
        p=adj=''
        if primary:
            p=np.mean(abs(signs@v/16)>=abs(v.mean())-1e-12)
            assert p==signflip_independent(v.tolist())
        rows.append(dict(optimizer=opt,contrast=label,estimate=v.mean(),low=lo,high=hi,p=p,holm=adj))
    for pair,a,b in [('A','scalar','keys'),('B','grid','shear')]:
        x,y,u,v=[cells[k] for k in [a+'12',a+'23',b+'12',b+'23']]
        d=(y-x+v-u)/2
        g=(u-x+v-y)/2
        assert np.allclose(d+g,v-x)
        add(pair+'_dimension',d)
        add(pair+'_layout',g)
        add(pair+'_interaction',(v-y)-(u-x))
        add(pair+'_diagonal',v-x,False)
        add(a+'_padding',y-x,False)
        add(b+'_padding',v-u,False)
        add(pair+'_layout12',u-x,False)
        add(pair+'_layout23',v-y,False)
    add('native_padding',cells['scalar12']-cells['scalar1'])
    add('native_layout',cells['keys12']-cells['scalar12'])
    add('native_total',cells['keys12']-cells['scalar1'],False)
primary=sorted([r for r in rows if r['p']!=''],key=lambda r:r['p'])
assert len(primary)==24
for i,r in enumerate(primary):
    r['holm']=min(1,max((24-j)*a['p'] for j,a in enumerate(primary[:i+1])))
    assert r['holm']==min(1,max(a['p']*sum(b['p']>=a['p'] for b in primary) for a in primary if a['p']<=r['p']))
save('contrasts.csv',rows)
save('cells.csv',means)
save('paths.csv',paths)
print('Verified 1728 runs, 10368 checkpoints, 24 tests.')
for r in rows:
    if r['p']!='' or r['contrast']=='native_total':
        print(r['optimizer'],r['contrast'],*[round(float(r[k]),5) if r[k]!='' else '-' for k in ['estimate','low','high','holm']])
