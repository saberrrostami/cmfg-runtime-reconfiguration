"""Exploratory 3x3 shared-budget/cadence factorial; first ten sorted holdout seeds, four focal shock cells."""
import argparse,csv,json,sys,math,time,multiprocessing as mp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observation_and_seed_analyses"))
import run_revision as rr

KEY=('scale','regime','family','seed','archived_capability')
def run(job):
    orig,b,i=job
    t={**orig,'overrides':{**orig.get('overrides',{}),'decision_process.decisions_per_epoch':b,'reconfiguration.review_interval':i}}
    r=rr.simulation(('proactive_replay' if orig['capability']=='proactive_recomposition' else 'failure_replay',t))
    return {**r,'source_task_signature_sha256':rr.engine.signature(orig),'budget':b,'interval':i}
def main():
    p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--seeds',type=int,default=10);a=p.parse_args()
    root=a.frozen.resolve(); ts=[json.loads(l) for l in (root/'tasks_v20/CORE_MATCHED.jsonl').read_text().splitlines()];ts=[t for t in ts if t['scale'] in ('small','large') and t['regime'] in ('demand_shock','compound') and t['capability'] in ('failure_recomposition','proactive_recomposition')];seeds=sorted({t['seed'] for t in ts})[:a.seeds];ts=[t for t in ts if t['seed'] in seeds];assert len(ts)==24*len(seeds)
    jobs=[(t,b,i) for b in (3,6,9) for i in (3,1,6) for t in ts];print('Seeds',seeds,'runs',len(jobs),flush=True)
    prior={(r['capability'],rr.key(r)):r for r in rr.data_rows(root/'data/v20_stage1/CORE_MATCHED.csv')}
    done=set();start=time.monotonic()
    def key(r):return tuple(str(r[k]) for k in (*KEY,'budget','interval'))
    def verify(r):
        orig=prior[(r['archived_capability'],rr.key(r))];assert r['source_task_signature_sha256']==orig['task_signature_sha256'];assert int(r['arrived_orders'])==int(orig['arrived_orders'])
        if int(r['budget'])==3 and int(r['interval'])==3:rr.verify(r,prior)
    if a.output.exists():
        for r in rr.data_rows(a.output):verify(r);done.add(key(r))
    jobs=[(t,b,i) for t,b,i in jobs if key({**t,'archived_capability':t['capability'],'budget':b,'interval':i}) not in done]
    with a.output.open('a',newline='') as f,mp.get_context('spawn').Pool(a.workers,rr.initialize,(root,)) as pool:
        w=None
        for j,r in enumerate(pool.imap_unordered(run,jobs,chunksize=2),1):
            verify(r)
            if w is None:
                w=csv.DictWriter(f,fieldnames=r.keys());
                if not done:w.writeheader()
            w.writerow(r);f.flush()
            if j%60==0 or j==len(jobs):print(f'{j}/{len(jobs)} verified; {time.monotonic()-start:.1f}s',flush=True)
if __name__=='__main__':main()
