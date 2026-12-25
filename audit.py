from pathlib import Path
import csv,json,itertools,statistics,collections,math,sys
import numpy as np
a=Path(sys.argv[1])
def read(p):
 with (a/p).open() as f:return list(csv.DictReader(f))
def verify(label,sets):
 n=len(sets[0][0])
 signs=np.array(list(itertools.product([-1,1],repeat=n)),float)
 vals=[];target=[]
 for v,row,avg,p,adj in sets:
  assert len(v)==n and abs(np.mean(v)-float(row[avg]))<1e-12
  raw=np.mean(abs(signs@v/n)>=abs(np.mean(v))-1e-12)
  assert abs(raw-float(row[p]))<1e-12,(row,raw)
  vals.append(raw);target.append(float(row[adj]))
 for i,p in enumerate(vals):
  assert abs(target[i]-min(1,max(q*sum(t>=q for t in vals) for q in vals if q<=p)))<1e-12
 print(label,len(vals),'paired means, exact tests and Holm values verified')
d='runs/final_v1_20260912/'
x={(r['instance_id'],r['method']):float(r['mean_gap']) for r in read(d+'per_instance_method_means.csv') if r['family']=='path' and r['n']=='12' and r['k']=='6'}
verify('Small paths',[([x[i,m]-x[i,'key_cma'] for i,m in x if m==r['contrast'].split('_minus')[0]],r,'mean_difference','exact_sign_flip_p','holm_adjusted_p') for r in read(d+'primary_contrasts.csv')])
d='runs/v2_final_20260914/'
raw=read(d+'main_5000_runs.csv')
assert len(raw)==len(set(r['run_id'] for r in raw))==19800
assert all(int(r['valid_objective_calls'])==5000 for r in raw)
m=collections.defaultdict(list)
for r in raw:m[r['condition'],r['instance_key'],r['method']].append(float(r['best_value']))
assert all(len(v)==10 for v in m.values())
v={k:statistics.mean(b) for k,b in m.items()}
verify('Crossed benchmark',[([v[c,i,k]-v[c,i,r['key_method']] for c,i,k in v if c==r['condition'] and k==r['scalar_method']],r,'mean_difference','exact_signflip_p','holm_adjusted_p_12') for r in read(d+'primary_contrasts.csv')])
for r in read(d+'condition_method_summary.csv'):
 assert abs(float(r['mean_objective'])-np.mean([v[c,i,k] for c,i,k in v if c==r['condition'] and k==r['method']]))<1e-12
print('All 165 condition means verified')
d='enhancement/rank_order_analysis_20260926/'
verify('Training comparison',[([float(q['focal_mean'])-float(q['reference_mean']) for q in read(d+'primary_source_effects.csv') if q['contrast_index']==r['contrast_index']],r,'mean_difference','exact_signflip_p','holm_adjusted_p_12') for r in read(d+'primary_contrasts.csv')])
d='dimension_20261225/tables/'
verify('Matched inputs',[([float(q['paired_difference']) for q in read(d+'predefined_contrasts_path_differences.csv') if (r['optimizer'],r['contrast'])==(q['optimizer'],q['contrast'])],r,'mean_difference','exact_signflip_p','holm_adjusted_p_27') for r in read(d+'predefined_contrasts.csv')])
d='geometry_20261225/'
g={(r['optimizer'],r['cell']):[] for r in read(d+'paths.csv')}
for r in sorted(read(d+'paths.csv'),key=lambda v:v['path']):g[r['optimizer'],r['cell']].append(float(r['cost']))
sets=[]
for r in read(d+'contrasts.csv'):
 if not r['p']:continue
 t=r['contrast']
 c={k:np.array(v) for (o,k),v in g.items() if o==r['optimizer']}
 l,h=('scalar','keys') if t.startswith('A') else ('grid','shear')
 x,y,z,w=[c[i] for i in (l+'12',l+'23',h+'12',h+'23')]
 v={'dimension':(y+w-x-z)/2,'layout':(z+w-x-y)/2,'interaction':w+x-y-z}.get(t.split('_')[-1])
 if t.startswith('native'):v=c['scalar12']-c['scalar1'] if t.endswith('padding') else c['keys12']-c['scalar12']
 sets.append((v,r,'estimate','p','holm'))
verify('Geometry',sets)
q=read('shares_20261225/paths.csv')
assert len(q)==72
draw=np.random.default_rng(261227).integers(24,size=(20000,24))
for opt in ['pooled','cma','de','pso']:
 x={k:np.array([np.mean([float(r[k]) for r in q if r['path']==p and opt in ('pooled',r['optimizer'])]) for p in sorted(set(r['path'] for r in q))]) for k in ['SN','PN','KN','SF','PF','KF','SH','PH','KH']}
 for r in read('shares_20261225/contributions.csv'):
  if r['optimizer']!=opt:continue
  R=r['reference'];t=x['SN']-x['KN'];v=t
  if R!='both':
   d={'pad_first':x['SN']-x['PN'],'shuffle_first':x['S'+R]-x['P'+R]}
   g=x['P'+R]-x['K'+R]
   u=d.get(r['route'],sum(d.values())/2)
   v={'geometry':g,'dimension':u,'assignment':t-g-u}[r['component']]
  b=v[draw].sum(axis=1)/24
  if r['unit']=='percent':b*=2400/t[draw].sum(axis=1)
  assert np.allclose(np.percentile(b,[2.5,97.5]),[float(r['low']),float(r['high'])],rtol=0,atol=1e-9)
print('All 148 attribution intervals verified')
