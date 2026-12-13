"""Supplementary S40 multiplicity sensitivity: paired master-seed t inference.
Run: python analyze_s40_adjusted.py expanded_episodes.csv output.csv
Primary evidence remains unchanged; pointwise bootstrap tables retained.
"""
import sys,itertools
import pandas as pd,numpy as np
from scipy.stats import t
D=pd.read_csv(sys.argv[1]); metrics=['completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction','cost_per_completed_work_unit']
idx=['regime','family','seed','extra_fraction','work_setting']; a=D.pivot(index=idx,columns='capability',values=metrics); v=(a.xs('failure_recomposition',axis=1,level=1)-a.xs('online_assignment',axis=1,level=1)).reset_index(); assert len(v)==2160
rows=[]
for scope,cols in [('pooled',[]),('scenario',['regime']),('controller',['family']),('scenario_controller',['regime','family'])]:
 groups=[((),v)] if not cols else v.groupby(cols)
 for lab,g in groups:
  if not isinstance(lab,tuple):lab=(lab,)
  z=g.groupby(['seed','extra_fraction','work_setting'])[metrics].mean(); levels=list(itertools.product([0,.1,.25,.5],['standard','half','zero']))
  for m in metrics:
   x={k:z[m].xs(k,level=['extra_fraction','work_setting']).sort_index().to_numpy() for k in levels}
   for k,val in x.items(): rows.append((scope,'matched','/'.join(lab),m,str(k),val))
   if scope in ('pooled','scenario'):
    for w in ['standard','half','zero']:
     for b0,b1 in [(0,.1),(0,.25),(0,.5),(.1,.25),(.25,.5)]:rows.append((scope,'incremental','/'.join(lab),m,f'capacity_{b0:g}_to_{b1:g}_at_{w}',x[b1,w]-x[b0,w]))
    for b in [0,.1,.25,.5]:
     for w0,w1 in [('standard','half'),('standard','zero'),('half','zero')]:rows.append((scope,'incremental','/'.join(lab),m,f'work_{w0}_to_{w1}_at_{b:g}',x[b,w1]-x[b,w0]))
    for b in [.1,.25,.5]:
     for w in ['half','zero']:rows.append((scope,'incremental','/'.join(lab),m,f'interaction_{b:g}_{w}',(x[b,w]-x[0,w])-(x[b,'standard']-x[0,'standard'])))
res=[]
for scope,typ,lab,m,k,x in rows:
 assert len(x)==30
 mean=x.mean(); se=x.std(ddof=1)/np.sqrt(len(x)); p=2*t.sf(abs(mean/se),29) if se else float(mean==0)
 res.append(dict(scope=scope,contrast_type=typ,group=lab,endpoint=m,contrast=k,mean=mean,se=se,p=p))
r=pd.DataFrame(res)
def holm(p):
 p=np.array(p); o=np.argsort(p); out=np.empty(len(p));out[o]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[o]));return out
for _,g in r.groupby(['scope','contrast_type']):
 n=len(g); crit=t.ppf(1-.05/(2*n),29); r.loc[g.index,'family_n']=n;r.loc[g.index,'holm_p']=holm(g.p);r.loc[g.index,'simultaneous_low']=g['mean']-crit*g.se;r.loc[g.index,'simultaneous_high']=g['mean']+crit*g.se
r['global_holm_p']=holm(r.p);r['global_low']=r['mean']-t.ppf(1-.05/(2*len(r)),29)*r.se;r['global_high']=r['mean']+t.ppf(1-.05/(2*len(r)),29)*r.se
r.to_csv(sys.argv[2],index=False)
print(r.groupby(['scope','contrast_type']).size());print(r[(r.scope=='pooled')&(r.contrast=='(0.5, \'zero\')')].to_string(index=False))
