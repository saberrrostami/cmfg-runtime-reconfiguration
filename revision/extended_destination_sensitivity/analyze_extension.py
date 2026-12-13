"""Matched 4 x 3 receiving-capacity analysis, using whole master-seed blocks."""
import argparse, csv, json, math
from itertools import product
from pathlib import Path
import numpy as np
from run_destination import METRICS
B=(0.,.1,.25,.5); W=('standard','half','zero'); P=('online_assignment','failure_recomposition'); S=('demand_shock','compound')
E=('completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction','cost_per_completed_work_unit')

def read(p):
 with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with open(p,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def key(r):return r['regime'],r['family'],int(r['seed']),r['capability'],float(r['extra_fraction']),r['work_setting']
def compare(a,b,fields):
 for m in fields:assert math.isclose(float(a[m]),float(b[m]),rel_tol=1e-12,abs_tol=1e-12),(key(a),m,a[m],b[m])
def main():
 p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('new',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 old,new=read(a.original),read(a.new);assert len(old)==1440 and len(new)==1620,(len(old),len(new));grid={}
 for origin,rows in [('archived_S38',old),('new_simulation',new)]:
  for r in rows:
   assert key(r) not in grid;assert r['scale']=='small';assert all(math.isfinite(float(r[m])) for m in METRICS)
   grid[key(r)]={**r,'evidence_origin':origin}
 f=sorted({r['family'] for r in old});seeds=sorted({int(r['seed']) for r in old});assert len(f)==3 and len(seeds)==30
 for s,fam,seed,w in product(S,f,seeds,W):
  ref=grid[s,fam,seed,P[0],0.,w]
  for b in B:
   k=s,fam,seed,P[0],b,w
   if k in grid:compare(ref,grid[k],METRICS+('eligible_provider_epochs','offered_extra_work'))
   else:grid[k]={**ref,'extra_fraction':b,'evidence_origin':'invariant_online_control_reuse'}
 for s,fam,seed,b,w in product(S,f,seeds,B,W):
  a0,t=[grid[s,fam,seed,p,b,w] for p in P];compare(a0,t,('arrived_orders',));compare(t,grid[s,fam,seed,P[1],0.,'standard'],('arrived_orders',));assert a0['source_task_signature_sha256']==grid[s,fam,seed,P[0],0.,'standard']['source_task_signature_sha256'];assert t['source_task_signature_sha256']==grid[s,fam,seed,P[1],0.,'standard']['source_task_signature_sha256']
  assert all(float(a0[m])==0 for m in ('provider_switches','eligible_provider_epochs','offered_extra_work'));assert (float(t['offered_extra_work'])>0)==bool(b and float(t['eligible_provider_epochs']))
  if w=='zero':assert float(t['repeated_work_added'])==0
 assert len(grid)==4320
 write(a.out/'expanded_episodes.csv',[grid[k] for k in sorted(grid)])
 draws=np.random.default_rng(31675).integers(0,30,(20000,30));rows=[];effects=[];by_family=[]
 def ci(v):return (float(v.mean()),*map(float,np.quantile(v[draws].mean(axis=1),[.025,.975])))
 def paired(scen,fams,b,w,e):return np.array([np.mean([float(grid[s,fam,seed,P[1],b,w][e])-float(grid[s,fam,seed,P[0],b,w][e]) for s,fam in product(scen,fams)]) for seed in seeds])
 def absmean(scen,fams,p,b,w,e):return np.mean([float(grid[s,fam,seed,p,b,w][e]) for s,fam,seed in product(scen,fams,seeds)])
 for label,scen in [('pooled',S),*((s,(s,)) for s in S)]:
  for e in E:
   arr={(b,w):paired(scen,f,b,w,e) for b,w in product(B,W)}
   for b,w in product(B,W):
    m,lo,hi=ci(arr[b,w]); rows.append(dict(condition=label,endpoint=e,extra_fraction=b,work_setting=w,n_seeds=30,online_mean=absmean(scen,f,P[0],b,w,e),failure_mean=absmean(scen,f,P[1],b,w,e),difference=m,ci_low=lo,ci_high=hi))
    for fam in f:
     m1,l1,h1=ci(paired(scen,(fam,),b,w,e));by_family.append(dict(condition=label,family=fam,endpoint=e,extra_fraction=b,work_setting=w,difference=m1,ci_low=l1,ci_high=h1))
   for w in W:
    for b0,b1 in [(0,.1),(0,.25),(0,.5),(.1,.25),(.25,.5)]:
     m,lo,hi=ci(arr[b1,w]-arr[b0,w]);effects.append(dict(condition=label,endpoint=e,contrast=f'capacity_{b0:g}_to_{b1:g}_at_{w}',mean=m,ci_low=lo,ci_high=hi))
   for b in B:
    for w0,w1 in [('standard','half'),('standard','zero'),('half','zero')]:
     m,lo,hi=ci(arr[b,w1]-arr[b,w0]);effects.append(dict(condition=label,endpoint=e,contrast=f'work_{w0}_to_{w1}_at_{b:g}',mean=m,ci_low=lo,ci_high=hi))
   for b in B[1:]:
    for w in ('half','zero'):
     m,lo,hi=ci((arr[b,w]-arr[0,w])-(arr[b,'standard']-arr[0,'standard']));effects.append(dict(condition=label,endpoint=e,contrast=f'interaction_{b:g}_{w}',mean=m,ci_low=lo,ci_high=hi))
 write(a.out/'expanded_contrasts.csv',rows);write(a.out/'incremental_effects.csv',effects);write(a.out/'family_contrasts.csv',by_family)
 summary={'logical_grid_rows':len(grid),'archived_rows':len(old),'new_runs':len(new),'reused_invariant_online_rows':len(grid)-len(old)-len(new),'master_seeds':seeds,'bootstrap_draws':20000,'interval':'pointwise percentile; exploratory, not multiplicity adjusted'}
 (a.out/'verification.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary))
if __name__=='__main__':main()
