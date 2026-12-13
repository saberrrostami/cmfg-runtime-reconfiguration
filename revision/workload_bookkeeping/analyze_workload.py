"""Seed-block paired exploratory analysis; all planned contrasts are retained.
Holm sign-flip p-values use common 100,000 Monte Carlo sign vectors (+1 correction);
Bonferroni simultaneous t intervals and Holm t are parametric sensitivity analyses.
Sign-flip inference assumes symmetry of independent seed-level differences.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
p=argparse.ArgumentParser();p.add_argument('episodes',type=Path);p.add_argument('output',type=Path);p.add_argument('--expected-seeds',type=int,default=30);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
D=pd.read_csv(a.episodes);keys=['scale','regime','family','seed','archived_capability','budget','interval','information'];assert not D.duplicated(keys).any() and not D.isna().any().any()
counts=D.groupby('seed').size();complete=counts[counts==144].index;D=D[D.seed.isin(complete)].copy();n=len(complete);assert n==a.expected_seeds,(n,a.expected_seeds);assert len(D)==144*n
assert (D.groupby(keys[:-1]).size()==2).all();assert (D.groupby(['scale','regime','family','seed']).arrived_orders.nunique()==1).all();assert (D.groupby(['scale','regime','family','seed','archived_capability']).source_task_signature_sha256.nunique()==1).all()
assert (D.initial+D.failure+D.proactive==D.decision_count).all();assert (D.proactive_keep+D.proactive_switch==D.proactive).all();assert (D.decision_count<=D.epochs*D.budget).all();assert np.allclose(D.completion_fraction,D.completed_orders/D.arrived_orders)
assert (D[D.archived_capability=='failure_recomposition'].proactive_switch==0).all()
metrics={'completion_fraction':100,'horizon_censored_all_order_tardiness':1,'on_time_fulfillment_fraction':100,'cost_per_completed_work_unit':1}; labels=['completion_pp','tardiness_epochs','on_time_pp','cost_per_work'];D['completion_pp']=D.completion_fraction*100;D['on_time_pp']=D.on_time_fulfillment_fraction*100;D['tardiness_epochs']=D.horizon_censored_all_order_tardiness;D['cost_per_work']=D.cost_per_completed_work_unit
I=['scale','regime','family','seed'];modes=['frozen','ledger'];budgets=[3,6,9];policies=['failure_recomposition','proactive_recomposition'];groups=['information','budget','archived_capability']; A={k:g.set_index(I)[labels].sort_index() for k,g in D.groupby(groups)}
records=[];arrays=[]
def add(typ,b,mode,policy,z):
    for sub,h in [('pooled',z),*[(f'{s}/{r}',h) for (s,r),h in z.groupby(level=['scale','regime'])],*[(f'family/{f}',h) for f,h in z.groupby(level='family')]]:
        for metric in labels:
            vals=h[metric].groupby(level='seed').mean().reindex(complete).to_numpy();assert np.isfinite(vals).all()
            records.append(dict(contrast=typ,budget=b,information=mode,policy=policy,subset=sub,metric=metric));arrays.append(vals)
# Pooled primary family = all planned contrasts. Subgroups adjusted separately.
for b in budgets:
    for c in policies:
        add('ledger_minus_frozen',b,'ledger-frozen',c,A['ledger',b,c]-A['frozen',b,c])
        if b!=3:
            for m in modes:add('budget_minus_3',b,m,c,A[m,b,c]-A[m,3,c])
            add('ledger_budget_interaction',b,'ledger-frozen',c,(A['ledger',b,c]-A['ledger',3,c])-(A['frozen',b,c]-A['frozen',3,c]))
    delta={m:A[m,b,policies[1]]-A[m,b,policies[0]] for m in modes}
    for m in modes:add('proactive_minus_failure',b,m,'matched',delta[m])
    add('ledger_effect_on_proactive_advantage',b,'ledger-frozen','matched',delta['ledger']-delta['frozen'])
Q=pd.DataFrame(records);X=np.array(arrays).T;mu=X.mean(0);se=X.std(0,ddof=1)/np.sqrt(n);Q['n_seeds']=n;Q['mean']=mu;Q['se']=se
rng=np.random.default_rng(20261212);idx=rng.integers(0,n,(20000,n));Q[['boot_lo','boot_hi']]=np.array([np.quantile(X[:,j][idx].mean(1),[.025,.975]) for j in range(X.shape[1])])
def ratio(a,b):
    out=np.zeros_like(a);np.divide(np.abs(a),b,out=out,where=b>0);out[(b==0)&(np.abs(a)>0)]=np.inf;return out
T=ratio(mu,se);Q['p_t']=2*t.sf(T,n-1)
def holm(p):
    order=np.argsort(p);out=np.empty_like(p);out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out
# Common sign flips and family max-T, using batches to bound memory.
B=100000;counts=np.zeros(len(Q));max_counts=np.zeros(len(Q));families=[np.flatnonzero(Q.subset=='pooled'),np.flatnonzero(Q.subset!='pooled')];squares=np.sum(X**2,axis=0)
for off in range(0,B,1000):
    signs=rng.choice([-1.,1.],size=(min(1000,B-off),n));fm=signs@X/n;fs=np.sqrt(np.maximum(0,(squares-n*fm**2)/(n-1)))/np.sqrt(n);Tf=ratio(fm,fs);counts+=(Tf>=T[None,:]-1e-10).sum(0)
    for j in families:max_counts[j]+=(Tf[:,j].max(1)[:,None]>=T[j][None,:]-1e-10).sum(0)
Q['p_signflip']=(counts+1)/(B+1);Q['p_maxT']=(max_counts+1)/(B+1)
for j in families:
    Q.loc[j,'family_n']=len(j);Q.loc[j,'p_holm_signflip']=holm(Q.loc[j,'p_signflip'].to_numpy());Q.loc[j,'p_holm_t']=holm(Q.loc[j,'p_t'].to_numpy());crit=t.ppf(1-.05/(2*len(j)),n-1);Q.loc[j,'simultaneous_t_lo']=mu[j]-crit*se[j];Q.loc[j,'simultaneous_t_hi']=mu[j]+crit*se[j]
assert (Q.p_maxT>=Q.p_signflip-1e-10).all();Q.to_csv(a.output/'all_contrasts.csv',index=False);Q[Q.subset=='pooled'].to_csv(a.output/'pooled_contrasts.csv',index=False);pd.concat([Q.iloc[:,:6],pd.DataFrame(X.T,columns=complete.astype(str))],axis=1).to_csv(a.output/'seed_contrasts.csv',index=False)
abs_=D.groupby(groups).agg(**{m:(m,'mean') for m in labels},deferrals=('deferrals','mean'),full_epoch_pct=('full_epochs','sum'),epochs=('epochs','sum'),keep=('proactive_keep','sum'),review=('proactive','sum'),ledger_verified_steps=('ledger_verified_steps','sum'),ledger_nonzero_steps=('ledger_nonzero_steps','sum')).reset_index();abs_['full_epoch_pct']*=100/abs_.epochs;abs_['keep_pct']=100*abs_.keep/abs_.review;abs_.to_csv(a.output/'absolute_and_audit.csv',index=False)
D.to_csv(a.output/'episodes_complete.csv',index=False);print('n',n,'rows',len(D),'fresh',sum(D.source=='fresh'),'ledger checks',D.ledger_verified_steps.sum(),'nonzero',D.ledger_nonzero_steps.sum());print(abs_[groups+labels+['deferrals','full_epoch_pct','keep_pct']].round(4).to_string(index=False));print(Q[Q.subset=='pooled'][['contrast','budget','information','policy','metric','mean','boot_lo','boot_hi','p_holm_signflip','p_maxT','p_holm_t','simultaneous_t_lo','simultaneous_t_hi']].round(4).to_string(index=False))
