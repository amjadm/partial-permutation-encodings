#!/usr/bin/env python3
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path

def signflip_independent(values):
    n=len(values); target=abs(sum(values)/n); exceed=0
    for assignment in range(2**n):
        total=0.0
        for i,value in enumerate(values): total += value if assignment&(1<<i) else -value
        if abs(total/n) >= target-1e-12: exceed+=1
    return exceed/(2**n)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output-root',type=Path,required=True); args=p.parse_args(); root=args.output_root
    reported=list(csv.DictReader(open(root/'tables'/'predefined_contrasts.csv')))
    paths=defaultdict(list)
    for row in csv.DictReader(open(root/'tables'/'predefined_contrasts_path_differences.csv')):
        paths[(row['optimizer'],row['contrast'])].append((int(row['path_id']),float(row['paired_difference'])))
    errors=[]; independent=[]
    for row in reported:
        key=(row['optimizer'],row['contrast']); values=[v for _pid,v in sorted(paths[key])]
        pvalue=signflip_independent(values); independent.append((key,pvalue))
        if not math.isclose(pvalue,float(row['exact_signflip_p']),abs_tol=1e-15): errors.append(f'sign-flip mismatch {key}')
    order=sorted(range(len(independent)),key=lambda i:independent[i][1]); running=0.0; adjusted={}
    for rank,index in enumerate(order):
        running=max(running,min(1.0,(len(order)-rank)*independent[index][1])); adjusted[independent[index][0]]=running
    for row in reported:
        key=(row['optimizer'],row['contrast'])
        if not math.isclose(adjusted[key],float(row['holm_adjusted_p_27']),abs_tol=1e-15): errors.append(f'Holm mismatch {key}')
    doc={'valid':not errors,'errors':errors,'contrasts_recomputed':len(reported),'sign_assignments_per_contrast':65536,
         'holm_family_size':27,'method':'independent bitwise sign enumeration and separate Holm step'}
    (root/'analysis'/'independent_statistics_audit.json').write_text(json.dumps(doc,indent=2)+'\n')
    if errors: raise RuntimeError(errors[:5])
    print(json.dumps(doc,indent=2))

if __name__=='__main__': main()
