#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, datetime as dt, itertools, json, math, statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from study import BUDGET, CHECKPOINTS, METHODS, OPTIMIZERS, PATH_IDS, REPETITIONS, shard_path

CONTRASTS = (
 ("block12_minus_lex12", {"block_grid_12":1,"lex_grid_12":-1}),
 ("block12_minus_scramble12", {"block_grid_12":1,"scramble_grid_12":-1}),
 ("lex12_minus_scramble12", {"lex_grid_12":1,"scramble_grid_12":-1}),
 ("ordinary_keys_minus_shuffled_keys", {"key_ordinary":1,"key_shuffled":-1}),
 ("block12_minus_block1", {"block_grid_12":1,"block_grid_1":-1}),
 ("lex12_minus_lex1", {"lex_grid_12":1,"lex_grid_1":-1}),
 ("block12_minus_ordinary_keys", {"block_grid_12":1,"key_ordinary":-1}),
 ("lex12_minus_ordinary_keys", {"lex_grid_12":1,"key_ordinary":-1}),
 ("difference_of_differences", {"block_grid_12":1,"block_grid_1":-1,"lex_grid_12":-1,"lex_grid_1":1}),
)

def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: raise ValueError(f"no rows for {path}")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0])); w.writeheader(); w.writerows(rows)

def load_all(root):
    results=[]; traces=[]
    for pid in PATH_IDS:
      for rep in REPETITIONS:
       for opt in OPTIMIZERS:
        doc=json.loads(shard_path(root,pid,rep,opt).read_text()); results.extend(doc["results"]); traces.extend(doc["traces"])
    return results,traces

def flatten_results(results):
    rows=[]
    for r in results:
        row={k:v for k,v in r.items() if k!="parameters"}
        for key in ("initial_physical_tuple","initial_decoded_physical_tuple","final_physical_tuple","best_physical_tuple"):
            row[key]=json.dumps(row[key],separators=(",",":"))
        row["parameters_json"]=json.dumps(r["parameters"],sort_keys=True,separators=(",",":"))
        rows.append(row)
    return rows

def validate(root, results, traces):
    errors=[]; expected_ids={f"{pid}-{rep}-{opt}-{method}" for pid in PATH_IDS for rep in REPETITIONS for opt in OPTIMIZERS for method in METHODS}
    ids=[r["run_id"] for r in results]
    if set(ids)!=expected_ids or len(ids)!=len(set(ids)): errors.append("run identifier grid incomplete or duplicated")
    by_run=defaultdict(list)
    for t in traces: by_run[t["run_id"]].append(t)
    arrays={}
    for pid in PATH_IDS:
        with np.load(root/"raw"/"instances"/f"path_{pid}.npz",allow_pickle=False) as data:
            arrays[pid]=(data["node_values"].copy(),data["edge_values"].copy())
    def independent_score(pid,candidate):
        c=tuple(int(x) for x in candidate)
        if len(c)!=6 or len(set(c))!=6 or any(x<0 or x>=12 for x in c):
            raise ValueError(f"infeasible tuple {c}")
        nodes,edges=arrays[pid]
        return .5*sum(float(nodes[x]) for x in c)/6 + .5*sum(float(edges[c[i],c[i+1]]) for i in range(5))/5
    starts=defaultdict(set)
    for r in results:
        starts[(r["path_id"],r["repetition"])].add(tuple(r["initial_decoded_physical_tuple"]))
        if tuple(r["initial_decoded_physical_tuple"]) != tuple(r["initial_physical_tuple"]) or r["initial_decode_changed"]:
            errors.append(f"initial physical coupling failure {r['run_id']}")
        if r["proposals"]!=BUDGET or r["valid_objective_calls"]!=BUDGET or r["proposal_budget"]!=BUDGET: errors.append(f"budget mismatch {r['run_id']}")
        if r["invalid_decoder_proposals"] or r["failure_status"]: errors.append(f"failure {r['run_id']}: {r['failure_status']}")
        try: rescored=independent_score(r["path_id"],r["best_physical_tuple"])
        except ValueError as exc: errors.append(f"final feasibility failure {r['run_id']}: {exc}"); continue
        if not math.isclose(rescored,r["best_value"],rel_tol=1e-12,abs_tol=1e-12): errors.append(f"final rescore mismatch {r['run_id']}")
        trace=sorted(by_run[r["run_id"]],key=lambda x:x["proposals"])
        if [x["proposals"] for x in trace]!=list(CHECKPOINTS): errors.append(f"checkpoint grid mismatch {r['run_id']}")
        best=[x["best_value"] for x in trace]
        if any(b>a+1e-15 for a,b in zip(best,best[1:])): errors.append(f"nonmonotone best {r['run_id']}")
        for t in trace:
            if t["valid_objective_calls"]!=t["proposals"]: errors.append(f"checkpoint call mismatch {r['run_id']}")
            try: rescored=independent_score(r["path_id"],t["best_physical_tuple"])
            except ValueError as exc: errors.append(f"checkpoint feasibility failure {r['run_id']}@{t['proposals']}: {exc}"); continue
            if not math.isclose(rescored,t["best_value"],rel_tol=1e-12,abs_tol=1e-12): errors.append(f"checkpoint rescore mismatch {r['run_id']}@{t['proposals']}")
    for key,values in starts.items():
        if len(values)!=1: errors.append(f"initial coupling mismatch {key}")
    setup=json.loads((root/"raw"/"setup_metadata.json").read_text())
    for rec in setup["records"]:
        path=root/"raw"/"maps"/f"permutation_{rec['path_id']}_{rec['repetition']}.npy"
        p=np.load(path,allow_pickle=False)
        if p.shape!=(665280,) or p.dtype!=np.uint32 or not np.array_equal(np.sort(p),np.arange(665280,dtype=np.uint32)):
            errors.append(f"invalid stored permutation {path.name}")
        if __import__('hashlib').sha256(np.ascontiguousarray(p).tobytes()).hexdigest()!=rec["permutation_sha256"]:
            errors.append(f"permutation hash mismatch {path.name}")
    return {"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"errors":errors,"valid":not errors,
            "run_count":len(results),"trace_count":len(traces),"expected_calls":len(results)*BUDGET,
            "observed_calls":sum(r["valid_objective_calls"] for r in results),"initial_groups":len(starts),
            "final_rescores":len(results),"checkpoint_rescores":len(traces),"stored_maps_checked":len(setup["records"])}

def exact_sign_p(values):
    obs=abs(statistics.mean(values)); count=0; n=len(values)
    for mask in range(1<<n):
        mean=sum(v*(1 if (mask>>i)&1 else -1) for i,v in enumerate(values))/n
        count += abs(mean) >= obs-1e-12
    return count/(1<<n)

def analyze(root, results, traces):
    tables=root/"tables"; analysis=root/"analysis"; analysis.mkdir(parents=True,exist_ok=True)
    write_csv(tables/"run_results.csv",flatten_results(results))
    trace_rows=[]
    for t in traces:
        row=t.copy(); row["best_physical_tuple"]=json.dumps(row["best_physical_tuple"],separators=(",",":")); trace_rows.append(row)
    write_csv(tables/"checkpoint_results.csv",trace_rows)
    grouped=defaultdict(list)
    for r in results: grouped[(r["optimizer"],r["representation"],r["path_id"])].append(r)
    path_means=[]; lookup={}
    for (opt,method,pid),rs in sorted(grouped.items()):
        if len(rs)!=4: raise RuntimeError(f"expected four repetitions: {(opt,method,pid)}")
        row={"optimizer":opt,"representation":method,"path_id":pid,"repetitions":len(rs),
             "mean_best_value":statistics.mean(r["best_value"] for r in rs),
             "mean_wall_seconds":statistics.mean(r["wall_seconds"] for r in rs),
             "mean_decoder_seconds":statistics.mean(r["decoder_seconds"] for r in rs),
             "mean_objective_seconds":statistics.mean(r["objective_seconds"] for r in rs),
             "mean_unique_tuples":statistics.mean(r["unique_tuples"] for r in rs),
             "mean_unique_subsets":statistics.mean(r["unique_subsets"] for r in rs),
             "mean_boundary_repairs":statistics.mean(r["boundary_repaired_proposals"] for r in rs)}
        path_means.append(row); lookup[(opt,method,pid)]=row["mean_best_value"]
    write_csv(tables/"path_method_means.csv",path_means)
    method_rows=[]
    for opt in OPTIMIZERS:
      for method in METHODS:
        rs=[r for r in results if r["optimizer"]==opt and r["representation"]==method]
        method_rows.append({"optimizer":opt,"representation":method,"runs":len(rs),
          "mean_best_value":statistics.mean(r["best_value"] for r in rs),"median_best_value":statistics.median(r["best_value"] for r in rs),
          "sd_best_value":statistics.stdev(r["best_value"] for r in rs),"mean_wall_seconds":statistics.mean(r["wall_seconds"] for r in rs),
          "median_wall_seconds":statistics.median(r["wall_seconds"] for r in rs),"total_wall_seconds":sum(r["wall_seconds"] for r in rs),
          "mean_decoder_seconds":statistics.mean(r["decoder_seconds"] for r in rs),"mean_objective_seconds":statistics.mean(r["objective_seconds"] for r in rs),
          "mean_unique_tuples":statistics.mean(r["unique_tuples"] for r in rs),"mean_unique_subsets":statistics.mean(r["unique_subsets"] for r in rs)})
    write_csv(tables/"method_summary_all_means_runtime.csv",method_rows)
    checkpoint_summary=[]
    for opt in OPTIMIZERS:
      for method in METHODS:
       for cp in CHECKPOINTS:
        rows=[t for t in traces if t["optimizer"]==opt and t["representation"]==method and t["proposals"]==cp]
        checkpoint_summary.append({"optimizer":opt,"representation":method,"checkpoint":cp,"runs":len(rows),
          "mean_best_value":statistics.mean(r["best_value"] for r in rows),"median_best_value":statistics.median(r["best_value"] for r in rows),
          "mean_elapsed_seconds":statistics.mean(r["elapsed_seconds"] for r in rows),"mean_unique_tuples":statistics.mean(r["unique_tuples"] for r in rows)})
    write_csv(tables/"checkpoint_summary.csv",checkpoint_summary)
    rng=np.random.default_rng(np.random.SeedSequence([20261226])); contrast_rows=[]; contrast_paths=[]
    for opt in OPTIMIZERS:
      for name,weights in CONTRASTS:
        values=[]
        for pid in PATH_IDS:
            value=sum(weight*lookup[(opt,method,pid)] for method,weight in weights.items()); values.append(value)
            contrast_paths.append({"optimizer":opt,"contrast":name,"path_id":pid,"paired_difference":value})
        boots=np.sort([statistics.mean(values[i] for i in rng.integers(0,16,16)) for _ in range(10000)])
        loo=[statistics.mean(values[j] for j in range(16) if j!=i) for i in range(16)]
        contrast_rows.append({"optimizer":opt,"contrast":name,"mean_difference":statistics.mean(values),
          "bootstrap_95_low":float(boots[250]),"bootstrap_95_high":float(boots[9750]),"exact_signflip_p":exact_sign_p(values),
          "first_better_wins":sum(v < -1e-12 for v in values),"ties":sum(abs(v)<=1e-12 for v in values),"first_worse_losses":sum(v > 1e-12 for v in values),
          "leave_one_out_min":min(loo),"leave_one_out_max":max(loo)})
    order=sorted(range(len(contrast_rows)),key=lambda i:contrast_rows[i]["exact_signflip_p"]); running=0.0; m=len(order)
    for rank,index in enumerate(order):
        adjusted=min(1.0,(m-rank)*contrast_rows[index]["exact_signflip_p"]); running=max(running,adjusted)
        contrast_rows[index]["holm_adjusted_p_27"]=running
    write_csv(tables/"predefined_contrasts_path_differences.csv",contrast_paths); write_csv(tables/"predefined_contrasts.csv",contrast_rows)
    decomp_paths=[]; decomp_summary=[]
    for opt in OPTIMIZERS:
      for assignment in ("block","lex"):
        rows=[]
        for pid in PATH_IDS:
            scalar=lookup[(opt,f"{assignment}_grid_1",pid)]; padded=lookup[(opt,f"{assignment}_padded12",pid)]
            active=lookup[(opt,f"{assignment}_grid_12",pid)]; key=lookup[(opt,"key_ordinary",pid)]
            row={"optimizer":opt,"assignment":assignment,"path_id":pid,"scalar_minus_key":scalar-key,
                 "scalar_minus_padded":scalar-padded,"padded_minus_active12":padded-active,"active12_minus_key":active-key}
            row["identity_residual"]=row["scalar_minus_key"]-(row["scalar_minus_padded"]+row["padded_minus_active12"]+row["active12_minus_key"])
            rows.append(row); decomp_paths.append(row)
        decomp_summary.append({"optimizer":opt,"assignment":assignment,**{f"mean_{k}":statistics.mean(r[k] for r in rows) for k in ("scalar_minus_key","scalar_minus_padded","padded_minus_active12","active12_minus_key","identity_residual")}})
    write_csv(tables/"scalar_key_decomposition_path.csv",decomp_paths); write_csv(tables/"scalar_key_decomposition_summary.csv",decomp_summary)
    return contrast_rows,method_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output-root",type=Path,required=True); args=p.parse_args(); root=args.output_root.resolve()
    results,traces=load_all(root); validation=validate(root,results,traces)
    (root/"analysis").mkdir(parents=True,exist_ok=True); (root/"analysis"/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    if not validation["valid"]: raise RuntimeError(f"validation failed: {validation['errors'][:10]}")
    contrasts,methods=analyze(root,results,traces)
    summary={"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"validation":validation,
             "predefined_contrasts":contrasts,"method_summary":methods,
             "warnings":["Failure to reject is not evidence of equivalence.","Decomposition terms are algebraic same-sample contrasts, not unique causal shares."]}
    (root/"analysis"/"analysis.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({"valid":True,"runs":validation["run_count"],"calls":validation["observed_calls"],"contrasts":len(contrasts)},indent=2))

if __name__=="__main__": main()
