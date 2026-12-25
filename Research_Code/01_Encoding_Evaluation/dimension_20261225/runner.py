#!/usr/bin/env python3
from __future__ import annotations

import argparse, concurrent.futures, datetime as dt, json, os, platform, sys
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/".mplconfig"))

from study import METHODS, OPTIMIZERS, PATH_IDS, REPETITIONS, run_shard, setup_assets, sha256, shard_path

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n"); tmp.replace(path)

def setup(root: Path, protocol: Path):
    marker=root/"raw"/"setup_metadata.json"
    if marker.exists(): raise RuntimeError(f"refusing to overwrite setup: {marker}")
    started=perf_counter(); setup_assets(root)
    manifest={"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
      "protocol_path":str(protocol.resolve()),"protocol_sha256":sha256(protocol),
      "study_path":str((Path(__file__).parent/"study.py").resolve()),
      "study_sha256":sha256(Path(__file__).parent/"study.py"),
      "runner_sha256":sha256(Path(__file__).resolve()),"python":sys.version,"platform":platform.platform(),
      "test_sha256":sha256(Path(__file__).parent/"test_study.py"),
      "reused_optimizer_path":str((Path(__file__).parents[1]/"enhancement"/"rank_order_study.py").resolve()),
      "reused_optimizer_sha256":sha256(Path(__file__).parents[1]/"enhancement"/"rank_order_study.py"),
      "methods":METHODS,"optimizers":OPTIMIZERS,"expected_trajectories":2880,
      "expected_scored_calls":14400000,"setup_command":" ".join(sys.argv),
      "setup_wall_seconds":perf_counter()-started,
      "numerical_thread_environment":{k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")}}
    write_json(root/"logs"/"execution_manifest.json",manifest)

def execute(root: Path, workers: int):
    tasks=[(str(root),pid,rep,opt) for pid in PATH_IDS for rep in REPETITIONS for opt in OPTIMIZERS if not shard_path(root,pid,rep,opt).exists()]
    print(json.dumps({"remaining_shards":len(tasks),"workers":workers}),flush=True); started=perf_counter(); completed=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run_shard,*task):task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            result=future.result(); completed+=1
            print(json.dumps({"progress":completed,"total":len(tasks),**result}),flush=True)
    print(json.dumps({"completed_new_shards":completed,"elapsed_seconds":perf_counter()-started}),flush=True)

def verify_complete(root: Path):
    expected=[shard_path(root,pid,rep,opt) for pid in PATH_IDS for rep in REPETITIONS for opt in OPTIMIZERS]
    missing=[str(p) for p in expected if not p.exists()]
    if missing: raise RuntimeError(f"missing {len(missing)} shards; first={missing[:3]}")
    runs=traces=0
    for path in expected:
        doc=json.loads(path.read_text()); runs+=len(doc["results"]); traces+=len(doc["traces"])
    if runs != 2880 or traces != 2880*6: raise RuntimeError(f"unexpected counts: runs={runs}, traces={traces}")
    return {"shards":len(expected),"runs":runs,"traces":traces}

def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("setup"); p.add_argument("--output-root",type=Path,required=True); p.add_argument("--protocol",type=Path,required=True)
    p=sub.add_parser("run"); p.add_argument("--output-root",type=Path,required=True); p.add_argument("--workers",type=int,default=4,choices=(1,2,3,4))
    p=sub.add_parser("verify"); p.add_argument("--output-root",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="setup": setup(args.output_root.resolve(),args.protocol.resolve())
    elif args.command=="run": execute(args.output_root.resolve(),args.workers)
    else: print(json.dumps(verify_complete(args.output_root.resolve()),indent=2))

if __name__=="__main__": main()
