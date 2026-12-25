"""Compare two executions and independently score the saved incumbents."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

original, replay = map(Path, sys.argv[1:])
report = {}
def require(test, message):
    if not test:
        raise ValueError(message)

def records(root, filename):
    with (root / 'tables' / filename).open() as stream:
        for row in csv.DictReader(stream):
            yield {k: v for k, v in row.items() if not k.endswith('_seconds')}

instances = {}
for folder, count in [('instances',16),('maps',64)]:
    files = sorted((original / 'raw' / folder).glob('*.*'))
    require(len(files)==count, folder)
    for source in files:
        other = replay / source.relative_to(original)
        if folder=='maps':
            require(np.array_equal(np.load(source),np.load(other)),source)
        else:
            with np.load(source) as a, np.load(other) as b:
                require(all(np.array_equal(a[k], b[k]) for k in a.files),source)
                instances[int(a['path_id'])] = a['node_values'], a['edge_values']
    report[folder] = count

for filename, count in [('run_results.csv',2880),('checkpoint_results.csv',17280)]:
    worst = 0.
    seen = set()
    for first, second in zip(records(original,filename),records(replay,filename),strict=True):
        require(first==second,first['run_id'])
        seen.add((first['run_id'],first['proposals']))
        x = np.array(json.loads(second['best_physical_tuple']))
        require(len(set(x))==len(x)==6 and x.min()>=0 and x.max()<12, x)
        nodes, edges = instances[int(second['path_id'])]
        cost = (nodes[x].mean()+edges[x[:-1], x[1:]].mean())/2
        error = abs(cost-float(second['best_value']))
        require(error < 1e-14,second['run_id'])
        worst = max(worst,float(error))
    require(len(seen)==count,filename)
    report[filename] = dict(matched_excluding_seconds=count,max_absolute_rescoring_error=worst)
for filename in ['predefined_contrasts.csv','predefined_contrasts_path_differences.csv','scalar_key_decomposition_summary.csv']:
    require((original/'tables'/filename).read_bytes()==(replay/'tables'/filename).read_bytes(),filename)
    report[filename] = 'identical'
report['valid'] = True
result = json.dumps(report,indent=2)
(replay/'analysis'/'lead_check.json').write_text(result+'\n')
print(result)
