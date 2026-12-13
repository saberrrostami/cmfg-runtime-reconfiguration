"""All prespecified cells, paired by seed, with pointwise percentile cluster bootstrap intervals."""
from pathlib import Path
import pandas as pd,numpy as np
import argparse
P=argparse.ArgumentParser();P.add_argument('directory',type=Path);args=P.parse_args();root=args.directory
D=pd.read_csv(root/'episodes.csv');keys=['budget','interval','scale','regime','family','seed'];cap='archived_capability';metrics={'completion_fraction':100,'horizon_censored_all_order_tardiness':1,'on_time_fulfillment_fraction':100,'cost_per_completed_work_unit':1}; labels={'completion_fraction':'completion_pp','horizon_censored_all_order_tardiness':'tardiness_epochs','on_time_fulfillment_fraction':'on_time_pp','cost_per_completed_work_unit':'cost_per_work'}
assert len(D)==2160 and not D.duplicated(keys+[cap]).any();assert D.seed.nunique()==10
F=D[D[cap]=='failure_recomposition'].set_index(keys).sort_index();R=D[D[cap]=='proactive_recomposition'].set_index(keys).sort_index();assert F.index.equals(R.index) and (F.arrived_orders==R.arrived_orders).all()
assert (F.proactive_switch==0).all()
delta=(R[list(metrics)]-F[list(metrics)])*pd.Series(metrics);delta=delta.rename(columns=labels)
base=delta.xs((3,3),level=['budget','interval']); rng=np.random.default_rng(20261212); idx=rng.integers(0,10,(20000,10))
def stat(a):
    a=np.asarray(a);assert a.shape==(10,);lo,hi=np.quantile(a[idx].mean(axis=1),[.025,.975]);return dict(mean=a.mean(),lo=lo,hi=hi)
rows=[]; contrasts=[]
for (b,i),g in delta.groupby(level=['budget','interval']):
    z=g.droplevel(['budget','interval']);diff=z-base
    for subset,group in [('pooled',z), *[(f'{s}/{r}',h) for (s,r),h in z.groupby(level=['scale','regime'])],*[(f'family/{f}',h) for f,h in z.groupby(level='family')]]:
        for m in z.columns:
            vals=group[m].groupby(level='seed').mean().sort_index(); change=diff.loc[group.index,m].groupby(level='seed').mean().sort_index()
            rows.append(dict(budget=b,interval=i,subset=subset,metric=m,**stat(vals)))
            contrasts.append(dict(budget=b,interval=i,subset=subset,metric=m,**stat(change)))
pd.DataFrame(rows).to_csv(root/'matched_effects.csv',index=False);pd.DataFrame(contrasts).to_csv(root/'interaction_vs_baseline.csv',index=False)
absrows=[]
for (b,i,c),g in D.groupby(['budget','interval',cap]):
    a={'budget':b,'interval':i,'capability':c};a.update({labels[k]:g[k].mean()*v for k,v in metrics.items()});a.update(review_count=int(g.proactive.sum()),switches=int(g.proactive_switch.sum()),keep_pct=100*g.proactive_keep.sum()/max(1,g.proactive.sum()),full_epoch_pct=100*g.full_epochs.sum()/g.epochs.sum(),review_contention_pct=100*g.review_epochs_full_pending.sum()/max(1,g.review_epochs.sum()),used_slot_pct=100*g.decision_count.sum()/(b*g.epochs.sum()));absrows.append(a)
pd.DataFrame(absrows).to_csv(root/'absolute_and_audit.csv',index=False)
print(pd.DataFrame(rows).query("subset=='pooled'").pivot(index=['budget','interval'],columns='metric',values='mean').round(4).to_string())
print(pd.DataFrame(rows).query("subset=='pooled'").round(4).to_string(index=False));print(pd.DataFrame(absrows).round(3).to_string(index=False))
changes=[]
for c,A in [("failure_recomposition",F),("proactive_recomposition",R)]:
    B=A.xs((3,3),level=['budget','interval'])
    for (b,i),g in A.groupby(level=['budget','interval']):
        g=g.droplevel(['budget','interval']);d=(g[list(metrics)]-B[list(metrics)])*pd.Series(metrics)
        for k in metrics:
            vals=d[k].groupby(level='seed').mean().sort_index();changes.append(dict(capability=c,budget=b,interval=i,metric=labels[k],**stat(vals)))
pd.DataFrame(changes).to_csv(root/'absolute_changes_vs_baseline.csv',index=False)
