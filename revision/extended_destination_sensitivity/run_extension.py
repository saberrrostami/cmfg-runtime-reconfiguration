"""Run missing unique treatments; identical Online capacity arms are reconstructed in analysis."""
import argparse,csv,json,multiprocessing as mp,time
from pathlib import Path
from run_destination import run, initialize

def main():
 p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=4); a=p.parse_args()
 tasks=[json.loads(s) for s in (a.frozen/'tasks_v20/CORE_MATCHED.jsonl').read_text().splitlines()]; tasks=[t for t in tasks if t['scale']=='small' and t['regime'] in ('demand_shock','compound') and t['capability'] in ('online_assignment','failure_recomposition')]
 combos=[(.1,'standard'),(.5,'standard'),(0.,'half'),(.25,'half'),(.1,'half'),(.5,'half'),(.1,'zero'),(.5,'zero')]
 jobs=[('destination',t,b,w) for b,w in combos for t in tasks if t['capability']=='failure_recomposition' or (b==0 and w=='half')]
 assert len(jobs)==1620
 keys=lambda r:(r['regime'],r['family'],str(r['seed']),r['capability'],float(r['extra_fraction']),r['work_setting'])
 done=set();exists=a.output.exists()
 if exists:
  with a.output.open() as f:done={keys(r) for r in csv.DictReader(f)}
 jobs=[j for j in jobs if (j[1]['regime'],j[1]['family'],str(j[1]['seed']),j[1]['capability'],j[2],j[3]) not in done]
 start=time.monotonic()
 with a.output.open('a',newline='') as f, mp.get_context('spawn').Pool(a.workers,initialize,(a.frozen.resolve(),)) as pool:
  writer=None
  for i,r in enumerate(pool.imap_unordered(run,jobs,chunksize=1),1):
   if writer is None:
    writer=csv.DictWriter(f,fieldnames=r.keys());
    if not exists:writer.writeheader()
   writer.writerow(r);f.flush()
   if i%30==0:print(f'{i}/{len(jobs)} new runs, {time.monotonic()-start:.1f}s',flush=True)
if __name__=='__main__':main()
