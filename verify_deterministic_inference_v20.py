from __future__ import annotations
from pathlib import Path
import hashlib,json,os,subprocess,tempfile
ROOT=Path(__file__).resolve().parent
FILES=['confirmatory_matched_inference_v20.csv','information_inference_v20.csv']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 baseline=None;runs=[]
 for hs in ['1','2','3']:
  with tempfile.TemporaryDirectory(prefix='v20det_') as td:
   env=os.environ.copy();env['PYTHONHASHSEED']=hs
   subprocess.run(['python','deterministic_worker_v20.py',td],cwd=ROOT,env=env,check=True,stdout=subprocess.DEVNULL)
   hashes={f:sha(Path(td)/f) for f in FILES}
   if baseline is None:baseline=hashes
   runs.append({'PYTHONHASHSEED':hs,'hashes':hashes,'matches_baseline':hashes==baseline})
 out={'status':'PASS' if all(x['matches_baseline'] for x in runs) else 'FAIL','scope':'inference-critical confirmatory and information tables','files':FILES,'pythonhashseeds':['1','2','3'],'runs':runs}
 (ROOT/'results/v20_stage1/deterministic_inference_check_v20.json').write_text(json.dumps(out,indent=2))
 if out['status']!='PASS':raise SystemExit(1)
 print(json.dumps({'status':'PASS','files':len(FILES),'processes':3}))
if __name__=='__main__':main()
