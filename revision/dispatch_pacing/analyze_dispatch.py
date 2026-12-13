"""Paired exploratory dispatch contrasts. Holm controls each reported family.
All planned pooled contrasts and secondary condition/family contrasts retained.
Sign-flip tests require symmetry of independent seed-level differences.
Simultaneous t intervals require approximately normal seed-level differences.
"""
import argparse
from pathlib import Path
import itertools,numpy as np,pandas as pd
from scipy.stats import t
p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('gate',type=Path);p.add_argument('paced',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
f=pd.read_csv(a.frozen);f=f[f.information=='frozen'].copy();g=pd.read_csv(a.gate);h=pd.read_csv(a.paced);assert len(f)==len(h)==2160 and len(g)==720
keys=['scale','regime','family','seed','archived_capability','budget','information'];I=keys[:4];modes=['frozen','paced'];pols=['failure_recomposition','proactive_recomposition'];metrics=['completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction','cost_per_completed_work_unit'];D=pd.concat([f,g,h],ignore_index=True);assert not D.duplicated(keys).any();assert (D.groupby(keys[:-1]).arrived_orders.nunique()==1).all();assert (D.groupby(keys[:-1]).source_task_signature_sha256.nunique()==1).all();assert (D.initial+D.failure+D.proactive==D.decision_count).all();assert (D.proactive_keep+D.proactive_switch==D.proactive).all();assert (D.decision_count<=D.epochs*D.budget).all();assert (D[D.information!='frozen'].deferrals==0).all();assert np.allclose(D.completion_fraction,D.completed_orders/D.arrived_orders)
D['completion_pp']=100*D.completion_fraction;D['on_time_pp']=100*D.on_time_fulfillment_fraction;D['tardiness_epochs']=D.horizon_censored_all_order_tardiness;D['cost_per_work']=D.cost_per_completed_work_unit;labels=['completion_pp','tardiness_epochs','on_time_pp','cost_per_work'];D.to_csv(a.output/'matched_episodes.csv',index=False)
A={k:v.set_index(I)[labels].sort_index() for k,v in D.groupby(['information','budget','archived_capability'])};absolute=D.groupby(['information','budget','archived_capability']).agg(**{m:(m,'mean') for m in labels},n=('seed','nunique'),deferrals=('deferrals','mean'),decisions=('decision_count','mean'),full_epochs=('full_epochs','sum'),epochs=('epochs','sum'),keep=('proactive_keep','sum'),reviews=('proactive','sum')).reset_index();absolute['full_epoch_pct']=100*absolute.full_epochs/absolute.epochs;absolute['keep_pct']=100*absolute.keep/absolute.reviews.replace(0,np.nan);absolute.to_csv(a.output/'absolute.csv',index=False)
seeds30=sorted(h.seed.unique());seeds10=sorted(g.seed.unique()); assert seeds10==seeds30[:10]
records=[];vectors=[]
def restrict(x,seeds):return x[x.index.get_level_values('seed').isin(seeds)]
def add(label,policy,budget,z,seeds,family,subgroups):
    z=restrict(z,seeds); assert len(z)==len(seeds)*12 and not z.isna().any().any()
    groups=[('pooled',z)]
    if subgroups:groups += [(f'{s}/{r}',q) for (s,r),q in z.groupby(level=['scale','regime'])]+[(f'family/{c}',q) for c,q in z.groupby(level='family')]
    for sub,q in groups:
        for m in labels:
            vals=q[m].groupby(level='seed').mean().reindex(seeds).to_numpy();assert np.isfinite(vals).all()
            records.append(dict(family=family if sub=='pooled' else family+'_subgroups',contrast=label,policy=policy,budget=budget,subset=sub,metric=m,n_seeds=len(seeds)));vectors.append(vals)
for b in (3,6,9):
    for pol in pols:
        add('paced_minus_frozen',pol,b,A['paced',b,pol]-A['frozen',b,pol],seeds30,'paced30',True)
        if b!=3:
            for m in modes:add(m+'_budget_minus3',pol,b,A[m,b,pol]-A[m,3,pol],seeds30,'paced30',True)
            add('pacing_budget_interaction',pol,b,(A['paced',b,pol]-A['paced',3,pol])-(A['frozen',b,pol]-A['frozen',3,pol]),seeds30,'paced30',True)
        for m in ('gate','paced'):
            cmp='frozen' if m=='gate' else 'gate'
            add(m+'_minus_'+cmp,pol,b,restrict(A[m,b,pol],seeds10)-restrict(A[cmp,b,pol],seeds10),seeds10,'dispatch10',False)
            if b!=3:add(m+'_budget_minus3',pol,b,restrict(A[m,b,pol]-A[m,3,pol],seeds10),seeds10,'dispatch10',False)
    for m in modes:add(m+'_proactive_minus_failure','matched',b,A[m,b,pols[1]]-A[m,b,pols[0]],seeds30,'paced30',True)
    add('pacing_effect_on_proactive_advantage','matched',b,(A['paced',b,pols[1]]-A['paced',b,pols[0]])-(A['frozen',b,pols[1]]-A['frozen',b,pols[0]]),seeds30,'paced30',True)
    add('gate_proactive_minus_failure','matched',b,A['gate',b,pols[1]]-A['gate',b,pols[0]],seeds10,'dispatch10',False)
Q=pd.DataFrame(records);rng=np.random.default_rng(20261212)
def holm(p):
    j=np.argsort(p);out=np.empty_like(p);out[j]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[j]));return out
def studentize(mean,se):
    o=np.zeros_like(mean);np.divide(np.abs(mean),se,out=o,where=se>0);o[(se==0)&(np.abs(mean)>0)]=np.inf;return o
for fam,sub in Q.groupby('family'):
    j=sub.index.to_numpy();X=np.array([vectors[k] for k in j]).T;n=len(X);mu=X.mean(0);se=X.std(0,ddof=1)/np.sqrt(n);T=studentize(mu,se);ss=(X**2).sum(0);B=2**n if n<=15 else 100000;counts=np.zeros(len(j));maxcounts=np.zeros(len(j));boot=rng.integers(0,n,(20000,n));ci=np.array([np.quantile(X[:,k][boot].mean(1),[.025,.975]) for k in range(X.shape[1])]);
    if n<=15:signs=np.array(list(itertools.product([-1.,1.],repeat=n)))
    for off in range(0,B,1000):
        s=signs[off:off+1000] if n<=15 else rng.choice([-1.,1.],size=(min(1000,B-off),n));m=s@X/n;v=np.sqrt(np.maximum(0,(ss-n*m**2)/(n-1)))/np.sqrt(n);tt=studentize(m,v);counts+=(tt>=T[None,:]-1e-10).sum(0);maxcounts+=(tt.max(1)[:,None]>=T[None,:]-1e-10).sum(0)
    pv=counts/B if n<=15 else (counts+1)/(B+1);pm=maxcounts/B if n<=15 else (maxcounts+1)/(B+1);crit=t.ppf(1-.05/(2*len(j)),n-1);pt=2*t.sf(T,n-1)
    for name,val in [('mean',mu),('se',se),('boot_lo',ci[:,0]),('boot_hi',ci[:,1]),('p_signflip',pv),('p_holm',holm(pv)),('p_maxT',pm),('p_holm_t',holm(pt)),('simultaneous_t_lo',mu-crit*se),('simultaneous_t_hi',mu+crit*se),('family_n',len(j))]:Q.loc[j,name]=val
Q.to_csv(a.output/'all_inference.csv',index=False);Q[Q.subset=='pooled'].to_csv(a.output/'pooled_inference.csv',index=False);print(absolute.round(4).to_string(index=False));print(Q.groupby('family').agg(n=('p_holm','size'),holm_significant=('p_holm',lambda x:sum(x<.05)),maxT_significant=('p_maxT',lambda x:sum(x<.05))))
print(Q[(Q.subset=='pooled')&(Q.policy=='proactive_recomposition')&(Q.contrast.isin(['paced_minus_frozen','paced_budget_minus3','paced_minus_gate']))][['family','contrast','budget','metric','mean','p_holm','p_maxT','simultaneous_t_lo','simultaneous_t_hi']].round(5).to_string(index=False))
print(Q[(Q.family=='paced30')&(Q.policy=='matched')][['contrast','budget','metric','mean','p_holm','simultaneous_t_lo','simultaneous_t_hi']].round(5).to_string(index=False))
