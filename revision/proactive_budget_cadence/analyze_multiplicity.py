"""Complete exploratory inference for S41; no simulation reruns required.
Primary diagnostic family: 36 pooled matched contrasts + 32 pooled interactions.
Secondary families: 476 subgroup matched/interaction contrasts; 64 absolute contrasts.
All contrasts are specified by design, not selected by results. Also global adjustments.
Exact two-sided sign-flip p-values assume symmetry of independent seed differences;
max-|t| uses identical flips across columns and assumes joint sign symmetry of true nulls.
Bonferroni simultaneous t intervals and Holm t sensitivity assume approximately normal
seed-level differences; pointwise percentile bootstrap is retained descriptively.
"""
from pathlib import Path
import itertools, argparse
import numpy as np
import pandas as pd
from scipy.stats import t

P=argparse.ArgumentParser();P.add_argument('directory',type=Path);root=P.parse_args().directory
D=pd.read_csv(root/'episodes.csv')
keys=['budget','interval','scale','regime','family','seed'];cap='archived_capability'
metrics={'completion_fraction':100,'horizon_censored_all_order_tardiness':1,'on_time_fulfillment_fraction':100,'cost_per_completed_work_unit':1}
labels=dict(zip(metrics,['completion_pp','tardiness_epochs','on_time_pp','cost_per_work']))
assert len(D)==2160 and not D.duplicated(keys+[cap]).any() and not D.isna().any().any()
assert (D.groupby(keys[:-1]+[cap]).size()==10).all()
assert (D.initial+D.failure+D.proactive==D.decision_count).all()
assert (D.proactive_keep+D.proactive_switch==D.proactive).all()
assert (D.decision_count<=D.epochs*D.budget).all()
assert np.allclose(D.completion_fraction,D.completed_orders/D.arrived_orders)
assert D.seed.nunique()==10
F=D[D[cap]=='failure_recomposition'].set_index(keys).sort_index(); R=D[D[cap]=='proactive_recomposition'].set_index(keys).sort_index()
assert F.index.equals(R.index) and (F.arrived_orders==R.arrived_orders).all()
assert (F.proactive_switch==0).all()
assert (D.groupby(['scale','regime','family','seed']).arrived_orders.nunique()==1).all()
assert (D.groupby(['scale','regime','family','seed',cap]).source_task_signature_sha256.nunique()==1).all()
seeds=sorted(D.seed.unique()); n=len(seeds); rng=np.random.default_rng(20261212); idx=rng.integers(0,n,(20000,n)); signs=np.array(list(itertools.product([-1,1],repeat=n)),dtype=float)
delta=((R[list(metrics)]-F[list(metrics)])*pd.Series(metrics)).rename(columns=labels)
base=delta.xs((3,3),level=['budget','interval'])
records=[]; arrays=[]
def add(typ,b,i,subset,m,series,policy='',reference=False):
    z=series.groupby(level='seed').mean().reindex(seeds).to_numpy();assert z.shape==(n,) and np.isfinite(z).all()
    family=('absolute' if typ=='absolute' else 'pooled' if subset=='pooled' else 'subgroups')
    records.append(dict(contrast=typ,budget=b,interval=i,subset=subset,capability=policy,metric=m,family=family,reference=reference))
    arrays.append(z)
for (b,i),g in delta.groupby(level=['budget','interval']):
    z=g.droplevel(['budget','interval']); diff=z-base
    for subset,h in [('pooled',z), *[(f'{s}/{r}',h) for (s,r),h in z.groupby(level=['scale','regime'])],*[(f'family/{f}',h) for f,h in z.groupby(level='family')]]:
        for m in z.columns:
            add('matched',b,i,subset,m,h[m]);add('interaction',b,i,subset,m,diff.loc[h.index,m],reference=(b,i)==(3,3))
for c,A in [('failure_recomposition',F),('proactive_recomposition',R)]:
    B=A.xs((3,3),level=['budget','interval'])
    for (b,i),g in A.groupby(level=['budget','interval']):
        d=(g.droplevel(['budget','interval'])[list(metrics)]-B[list(metrics)])*pd.Series(metrics)
        for k in metrics:add('absolute',b,i,'pooled',labels[k],d[k],c,reference=(b,i)==(3,3))
Q=pd.DataFrame(records); X=np.asarray(arrays).T; N=X.shape[1]; mu=X.mean(0); se=X.std(0,ddof=1)/np.sqrt(n)
Q['n_seeds']=n; Q['mean']=mu; Q['se']=se
Q[['pointwise_boot_lo','pointwise_boot_hi']]=np.array([np.quantile(X[:,j][idx].mean(1),[.025,.975]) for j in range(N)])
def ratio(a,b):
    out=np.zeros_like(a); np.divide(np.abs(a),b,out=out,where=b>0); out[(b==0)&(np.abs(a)>0)]=np.inf;return out
# Exact studentized sign-flip distribution; stable when a contrast is identically zero.
flipmean=signs@X/n
flipsd=np.sqrt(np.maximum(0,(np.sum(X**2,axis=0)-n*flipmean**2)/(n-1)))/np.sqrt(n)
T=ratio(mu,se); Tf=ratio(flipmean,flipsd)
# Assign identity and all-negative flips their directly computed statistic to avoid roundoff.
Tf[0]=Tf[-1]=T
Q['p_signflip']=np.mean(Tf>=T[None,:]-1e-12,axis=0)
Q['p_t']=2*t.sf(T,n-1)
# structural reference rows are descriptive, not hypotheses
Q.loc[Q.reference,['p_signflip','p_t']]=np.nan

def holm(p):
    p=np.asarray(p); order=np.argsort(p); out=np.empty_like(p);out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out

def adjust(j,suffix):
    j=np.asarray(j); m=len(j); crit=t.ppf(1-.05/(2*m),n-1); mx=Tf[:,j].max(1)
    Q.loc[j,'family_n'+suffix]=m
    Q.loc[j,'p_holm_signflip'+suffix]=holm(Q.loc[j,'p_signflip'])
    Q.loc[j,'p_holm_t'+suffix]=holm(Q.loc[j,'p_t'])
    Q.loc[j,'p_maxT_signflip'+suffix]=np.mean(mx[:,None]>=T[j][None,:]-1e-12,axis=0)
    Q.loc[j,'simultaneous_t_lo'+suffix]=mu[j]-crit*se[j];Q.loc[j,'simultaneous_t_hi'+suffix]=mu[j]+crit*se[j]
    Q.loc[j,'bonferroni_t_critical'+suffix]=crit
for f,k in Q[~Q.reference].groupby('family'):adjust(k.index,'')
adjust(Q.index[~Q.reference],'_global')
assert Q[~Q.reference].groupby('family').size().to_dict()=={'absolute':64,'pooled':68,'subgroups':476}
assert (Q.loc[~Q.reference,'p_maxT_signflip']>=Q.loc[~Q.reference,'p_signflip']-1e-12).all()
assert (Q.loc[~Q.reference,'p_holm_signflip']>=Q.loc[~Q.reference,'p_signflip']-1e-12).all()
Q.to_csv(root/'all_adjusted_inference.csv',index=False)
Q[Q.family=='pooled'].to_csv(root/'S41_pooled_adjusted.csv',index=False)
Q[Q.family=='subgroups'].to_csv(root/'S41_subgroups_adjusted.csv',index=False)
Q[Q.family=='absolute'].to_csv(root/'S41_absolute_adjusted.csv',index=False)
Z=pd.DataFrame(X.T,columns=[str(s) for s in seeds]);pd.concat([Q.iloc[:,:8],Z],axis=1).to_csv(root/'seed_level_contrasts.csv',index=False)
print('Rows:',len(Q),'hypotheses:',sum(~Q.reference))
for f,h in Q[~Q.reference].groupby('family'):
    print(f,len(h),{c:int((h[c]<.05).sum()) for c in ['p_signflip','p_holm_signflip','p_maxT_signflip','p_holm_t','p_maxT_signflip_global','p_holm_t_global']},'simultaneous intervals excluding zero',int(((h.simultaneous_t_lo>0)|(h.simultaneous_t_hi<0)).sum()))
    print(h.loc[(h.p_maxT_signflip<.05)|(h.p_holm_t<.05),['contrast','budget','interval','subset','capability','metric','mean','p_maxT_signflip','p_holm_t','simultaneous_t_lo','simultaneous_t_hi']].to_string(index=False))
print(Q.query("family=='pooled' and contrast=='matched'")[['budget','interval','metric','mean','pointwise_boot_lo','pointwise_boot_hi','p_signflip','p_holm_signflip','p_maxT_signflip','p_holm_t','simultaneous_t_lo','simultaneous_t_hi']].round(5).to_string(index=False))
