"""Rebuild component estimates from checkpoint means with standard library arithmetic."""
import csv, json, sys, math, statistics, collections
from pathlib import Path
root=Path(sys.argv[1])
groups=collections.defaultdict(list)
seen=set()
for path in (root/'raw').glob('*.json'):
    for run,trace in json.loads(path.read_text()):
        name=run['representation']
        opt=run['optimizer']
        key=(opt,run['path_id'],run['repetition'],name)
        assert key not in seen
        seen.add(key)
        assert trace[-1]['proposals']==5000
        for group in (opt,'pooled'): groups[group,name].append(trace[-1]['best_value'])
assert len(seen)==2592
def table(f):
    with open(root/f) as stream:return list(csv.DictReader(stream))
rows=table('contributions.csv')
count=0
for mean in table('means.csv'):
    opt=mean.pop('optimizer')
    c={k:statistics.fmean(groups[opt,k]) for k in mean}
    assert all(abs(c[k]-float(mean[k]))<1e-13 for k in mean)
    total=c['SN']-c['KN']
    for r in rows:
        if r['optimizer']!=opt:continue
        ref=r['reference']
        expected=total
        if ref!='both':
            # Path through padded natural cells and path through shuffled scalar cells.
            path1=[c[k] for k in ['SN','PN','P'+ref,'K'+ref,'KN']]
            path2=[c[k] for k in ['SN','S'+ref,'P'+ref,'K'+ref,'KN']]
            def calc(path,order):
                return math.fsum(v-w for v,w,label in zip(path,path[1:],order) if label==r['component'][0])
            p=calc(path1,'daga')
            q=calc(path2,'adga')
            expected={'pad_first':p,'shuffle_first':q,'average':(p+q)/2}[r['route']]
        if r['unit']=='percent':expected*=100/total
        assert abs(expected-float(r['estimate']))<1e-9
        count+=1
assert count==len(rows)
print('Independent reconstruction passed for',count,'estimates from',len(seen),'endpoint checkpoints.')
