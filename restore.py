"""Run after unpacking the deposit. Supply the official ALL_tsp.tar.gz as the argument."""
from pathlib import Path
import gzip,tarfile,sys,json,hashlib,shutil
p=Path('Research_Articles/01_Encoding_Evaluation')
src=p/'v2/sources'
sys.path.insert(0,'Research_Code/01_Encoding_Evaluation/src')
from encoding_eval.v2_benchmarks import load_tsplib
manifest={n.removeprefix('./'):h for h,n in (s.split('  ',1) for s in (src/'V2_SOURCE_MANIFEST.sha256').read_text().splitlines())}
archive=Path(sys.argv[1])
def valid(name,data):
 if hashlib.sha256(data).hexdigest()!=manifest[name]:raise ValueError(name)
valid('ALL_tsp.tar.gz',archive.read_bytes())
(src/'tsplib_raw').mkdir(exist_ok=True)
with tarfile.open(archive) as tf:
 for name in manifest:
  if name.startswith('tsplib_raw/') and name.endswith('.gz'):
   data=tf.extractfile(Path(name).name).read()
   valid(name,data)
   plain=gzip.decompress(data)
   valid(name[:-3],plain)
   (src/name).write_bytes(data)
   (src/name[:-3]).write_bytes(plain)
if archive.resolve()!=(src/archive.name).resolve():shutil.copyfile(archive,src/'ALL_tsp.tar.gz')
d=p/'runs/v2_final_20260914'
items=json.loads((d/'instances_without_coordinates.json').read_text())
for i,r in enumerate(items):
 if r['family']=='tsplib':
  v=load_tsplib(src/'tsplib_raw'/(r['name']+'.tsp'),r['instance_id'])
  items[i]={'instance_key':r['instance_key'],**v.as_dict()}
buf=(json.dumps(items,separators=(',',':'))+'\n').encode()
if hashlib.sha256(buf).hexdigest()!=(d/'instances.sha256').read_text().strip():raise ValueError('reconstruction')
(d/'instances.json').write_bytes(buf)
print('All original instance records restored and verified.')

