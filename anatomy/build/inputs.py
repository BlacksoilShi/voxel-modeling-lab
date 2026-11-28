"""Fetch the pinned source inventory, checking SHA-256 before making each file available."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,tempfile
from pathlib import Path
INVENTORY=Path(__file__).resolve().parents[1]/'sources'/'inputs.json'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args()
 def fetch(item):
  dst=a.directory/item['path'];dst.parent.mkdir(exist_ok=True,parents=True)
  if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest()==item['sha256']:return
  with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:tmp=Path(f.name)
  try:
   subprocess.run(['curl','--fail','--location','--silent','--show-error','--retry','3','--max-time','600',item['url'],'-o',str(tmp)],check=True)
   if hashlib.sha256(tmp.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Source checksum changed: '+str(dst))
   os.replace(tmp,dst)
  finally:tmp.unlink(missing_ok=True)
 with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(fetch,json.loads(INVENTORY.read_text())))
 meta=json.loads((a.directory/'dr-details.json').read_text());selected=[r for r in meta['structures'] if (a.directory/'za'/(r['id'].removeprefix('group:')+'.glb')).exists()]
 (a.directory/'za/structures.json').write_text(json.dumps(selected))
if __name__=='__main__':main()
