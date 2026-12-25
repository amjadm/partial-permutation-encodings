"""Use a fresh directory in every child process, including with macOS spawn."""
import run
from pathlib import Path
import sys, json, concurrent.futures
run.root=Path(sys.argv[1]).resolve()
if __name__=='__main__':
    assert not run.root.exists()
    stats=run.precheck()
    (run.root/'raw').mkdir(parents=True)
    (run.root/'preflight.json').write_text(json.dumps(stats,indent=2))
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for i,f in enumerate(pool.map(run.task,run.jobs)): print(i+1,f,flush=True)
