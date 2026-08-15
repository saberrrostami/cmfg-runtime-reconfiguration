from __future__ import annotations
from pathlib import Path
import hashlib,json,math
import numpy as np,pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data/v20_stage1';RES=ROOT/'results/v20_stage1';RES.mkdir(parents=True,exist_ok=True)
PRIMARY=['cost_per_completed_work_unit','completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction']
SECONDARY=['cost_per_arrived_order','cost_per_completed_order','cost_per_on_time_fulfilled_order','on_time_rate_completed','remaining_work_per_arrived_order','backup_initial_assignments','backup_transfers','backup_activations','maximum_performance_loss','recovery_time','cumulative_unmet_demand']
FAMILIES=['myopic','reliability_slack','bounded_assignment_search']
CONTRASTS=[
 ('A_static_matched_vs_online','static_matched','online_assignment'),
 ('B_online_vs_failure','online_assignment','failure_recomposition'),
 ('C_failure_vs_proactive','failure_recomposition','proactive_recomposition'),
 ('E1_proactive_vs_overflow','proactive_recomposition','backup_overflow'),
 ('E2_proactive_vs_transfer','proactive_recomposition','backup_transfer'),
 ('E3_proactive_vs_combined','proactive_recomposition','backup_combined'),
]
def dseed(label):return int.from_bytes(hashlib.sha256(('V20|'+label).encode()).digest()[:8],'big')%(2**32-1)
def paired(a,b,endpoint,label,B=12000,R=50000):
    k=['seed','scale','regime'];x=a[k+[endpoint]].merge(b[k+[endpoint]],on=k,suffixes=('_a','_b'),validate='one_to_one');dcell=x[endpoint+'_b']-x[endpoint+'_a'];ds=dcell.groupby(x.seed).mean().to_numpy();effect=float(ds.mean());rng=np.random.default_rng(dseed(label+'|boot'))
    try:
        ci=stats.bootstrap((ds,),np.mean,confidence_level=.95,n_resamples=B,method='BCa',random_state=rng).confidence_interval;lo,hi=float(ci.low),float(ci.high);method='BCa'
        if not np.isfinite([lo,hi]).all():raise ValueError
    except Exception:
        boot=np.mean(rng.choice(ds,(B,len(ds)),replace=True),axis=1);lo,hi=map(float,np.quantile(boot,[.025,.975]));method='percentile'
    rng=np.random.default_rng(dseed(label+'|flip'));obs=abs(ds.mean());ge=0;done=0
    while done<R:
        n=min(5000,R-done);vals=np.abs((rng.choice([-1.,1.],size=(n,len(ds)))*ds).mean(1));ge+=int(np.sum(vals>=obs-1e-15));done+=n
    p=(ge+1)/(R+1);return dict(effect=effect,ci_low=lo,ci_high=hi,ci_method=method,median=float(np.median(ds)),q1=float(np.quantile(ds,.25)),q3=float(np.quantile(ds,.75)),raw_p=p,mcse=math.sqrt(p*(1-p)/(R+1)),n_master_seeds=len(ds),positive_fraction=float(np.mean(ds>0)),negative_fraction=float(np.mean(ds<0)))
def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);adj=np.empty(len(p));run=0
    for rank,idx in enumerate(order):run=max(run,(len(p)-rank)*p[idx]);adj[idx]=min(1,run)
    return adj
def main():
    core=pd.read_csv(DATA/'CORE_MATCHED.csv');static=pd.read_csv(DATA/'STATIC_TEST.csv');info=pd.read_csv(DATA/'I_TEST.csv');rob=pd.read_csv(DATA/'ROBUSTNESS.csv');sel=pd.read_csv(DATA/'SELECTION_SENSITIVITY.csv');lat=pd.read_csv(DATA/'LATENCY_SINGLE_PROCESS.csv')
    cols=PRIMARY+SECONDARY+['remaining_work_per_arrived_order','provider_switches_per_100_orders','repeated_work_per_arrived_order']
    core.groupby(['family','capability'],as_index=False)[cols].mean().to_csv(RES/'matched_absolute_means_v20.csv',index=False)
    static.groupby('method',as_index=False)[cols].mean().to_csv(RES/'engineered_static_absolute_means_v20.csv',index=False)
    # Primary matched capability contrasts
    rows=[]
    for cname,A,B in CONTRASTS:
      famrows=[]
      for fam in FAMILIES:
        a=core[(core.family==fam)&(core.capability==A)];b=core[(core.family==fam)&(core.capability==B)]
        for ep in PRIMARY:
          r=paired(a,b,ep,f'{cname}|{fam}|{ep}');r.update(family=fam,comparison=cname,policy_A=A,policy_B=B,endpoint=ep,difference='B_minus_A',estimand='matched permission/information-state capability contrast with fixed controller anchor');famrows.append(r)
      q=holm([r['raw_p'] for r in famrows])
      for r,x in zip(famrows,q):r['holm_p']=float(x);r['confirmatory']=True;rows.append(r)
    inf=pd.DataFrame(rows);inf.to_csv(RES/'confirmatory_matched_inference_v20.csv',index=False)
    # Engineered static comparisons are benchmarks, never capability effects.
    br=[]
    for method in ['static|capacity_balanced','static|reliability_capacity']:
      a=static[static.method==method]
      for fam in FAMILIES:
        b=core[(core.family==fam)&(core.capability=='online_assignment')]
        for ep in PRIMARY:
          r=paired(a,b,ep,f'benchmark|{method}|{fam}|{ep}',B=8000,R=30000);r.update(static_method=method,family=fam,online_policy=f'{fam}|online_assignment',endpoint=ep,interpretation='external engineered-static benchmark comparison; not a pure capability effect');br.append(r)
    pd.DataFrame(br).to_csv(RES/'engineered_static_benchmark_inference_v20.csv',index=False)
    # Cell effects
    cell=[]
    for cname,A,B in CONTRASTS:
      for fam in FAMILIES:
        a=core[(core.family==fam)&(core.capability==A)];b=core[(core.family==fam)&(core.capability==B)]
        for scale in ['small','medium','large']:
          for regime in ['normal','demand_shock','disruption','compound']:
            aa=a[(a.scale==scale)&(a.regime==regime)];bb=b[(b.scale==scale)&(b.regime==regime)]
            for ep in PRIMARY:
              x=aa[['seed',ep]].merge(bb[['seed',ep]],on='seed',suffixes=('_a','_b'));d=(x[ep+'_b']-x[ep+'_a']).to_numpy();rng=np.random.default_rng(dseed(f'cell|{cname}|{fam}|{scale}|{regime}|{ep}'));boot=np.mean(rng.choice(d,(5000,len(d)),replace=True),axis=1)
              cell.append(dict(comparison=cname,family=fam,scale=scale,regime=regime,endpoint=ep,mean_A=float(x[ep+'_a'].mean()),mean_B=float(x[ep+'_b'].mean()),effect_B_minus_A=float(d.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),median=float(np.median(d)),n=len(d)))
    pd.DataFrame(cell).to_csv(RES/'cell_level_effects_v20.csv',index=False)
    # Controller consistency
    cr=[]
    for (comp,ep),g in inf.groupby(['comparison','endpoint']):
      signs=np.sign(g.effect.to_numpy());same=bool(np.all(signs==signs[0]));sig=bool(np.all(g.holm_p<.05));cr.append(dict(comparison=comp,endpoint=ep,consistent_direction=same,all_three_holm_significant=sig,capability_level_claim_allowed=same and sig,direction='increase' if same and signs[0]>0 else ('decrease' if same and signs[0]<0 else 'mixed')))
    pd.DataFrame(cr).to_csv(RES/'controller_consistency_v20.csv',index=False)
    # Backup mechanism accounting
    bg=core[core.capability.str.startswith('backup_')].groupby(['family','capability'],as_index=False)[['backup_activations','backup_initial_assignments','backup_transfers','completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction','cost_per_completed_work_unit']].mean()
    bg['initial_use_share']=bg.backup_initial_assignments/bg.backup_activations.replace(0,np.nan);bg['transfer_use_share']=bg.backup_transfers/bg.backup_activations.replace(0,np.nan);bg.to_csv(RES/'backup_mechanism_decomposition_v20.csv',index=False)
    # Interaction model
    mr=[]
    for fam in FAMILIES:
      z=core[core.family==fam]
      for ep in PRIMARY:
        formula=f'{ep} ~ C(capability)*C(scale)*C(regime)'
        try:model=smf.mixedlm(formula,data=z,groups=z.seed).fit(reml=False,method='lbfgs',maxiter=200,disp=False);mt='mixedlm'
        except Exception:model=smf.ols(formula,data=z).fit(cov_type='HC3');mt='OLS_HC3'
        for term,val in model.params.items():
          if 'capability' in term:mr.append(dict(family=fam,endpoint=ep,term=term,estimate=float(val),se=float(model.bse.get(term,np.nan)),p=float(model.pvalues.get(term,np.nan)),model_type=mt))
    pd.DataFrame(mr).to_csv(RES/'capability_scale_regime_interactions_v20.csv',index=False)
    # Information secondary
    ir=[];base=info[info.boundary=='current_observation']
    for b in sorted(set(info.boundary)-{'current_observation'}):
      for ep in PRIMARY:
        r=paired(base,info[info.boundary==b],ep,f'info|{b}|{ep}',B=8000,R=30000);r.update(boundary=b,reference='current_observation',endpoint=ep,interpretation_scope='best observed performance within the evaluated four-candidate policy library; secondary and policy-class dependent');ir.append(r)
    q=holm([r['raw_p'] for r in ir])
    for r,x in zip(ir,q):r['holm_p']=float(x)
    pd.DataFrame(ir).to_csv(RES/'information_inference_v20.csv',index=False)
    # Robustness exploratory pointwise
    rr=[]
    for pid,g in rob.groupby('point_id'):
      for A,B in [('static_matched','online_assignment'),('online_assignment','failure_recomposition'),('failure_recomposition','proactive_recomposition'),('proactive_recomposition','backup_overflow'),('proactive_recomposition','backup_transfer'),('proactive_recomposition','backup_combined')]:
        for ep in PRIMARY:
          r=paired(g[g.capability==A],g[g.capability==B],ep,f'rob|{pid}|{A}|{B}|{ep}',B=4000,R=15000);r.update(point_id=pid,policy_A=A,policy_B=B,endpoint=ep,exploratory=True,design='prespecified illustrative stress points');rr.append(r)
    pd.DataFrame(rr).to_csv(RES/'robustness_point_effects_v20.csv',index=False)
    # Selection sensitivity top-two
    sr=[]
    for (fam,scale,cid),g in sel.groupby(['family','scale','candidate_id']):
      for cname,A,B in CONTRASTS:
        for ep in PRIMARY:
          r=paired(g[g.capability==A],g[g.capability==B],ep,f'sel|{fam}|{scale}|{cid}|{A}|{B}|{ep}',B=5000,R=20000);r.update(family=fam,scale=scale,candidate_id=int(cid),comparison=cname,policy_A=A,policy_B=B,endpoint=ep);sr.append(r)
    sdf=pd.DataFrame(sr);sdf.to_csv(RES/'selection_sensitivity_effects_v20.csv',index=False)
    st=[]
    for (fam,scale,comp,ep),g in sdf.groupby(['family','scale','comparison','endpoint']):
      vals=g.effect.to_numpy();nz=vals[np.abs(vals)>1e-12];stable=bool(len(nz)<=1 or np.all(np.sign(nz)==np.sign(nz[0])));st.append(dict(family=fam,scale=scale,comparison=comp,endpoint=ep,candidate_count=len(g),direction_stable_across_top2=stable,min_effect=float(vals.min()),max_effect=float(vals.max())))
    stdf=pd.DataFrame(st);stdf.to_csv(RES/'selection_direction_stability_v20.csv',index=False)
    stdf.groupby('comparison',as_index=False).direction_stable_across_top2.agg(['mean','sum','count']).reset_index().to_csv(RES/'selection_stability_summary_v20.csv',index=False)
    # Pooled call-level latency
    lr=[]
    for (fam,cap),g in lat.groupby(['family','capability']):
      vals=[]
      for x in g.latency_values_json: vals.extend(json.loads(x))
      a=np.asarray(vals,float);lr.append(dict(family=fam,capability=cap,calls=len(a),median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)),p99_ms=float(np.quantile(a,.99)),maximum_ms=float(a.max()),fraction_lt_1ms=float(np.mean(a<1)),fraction_lt_5ms=float(np.mean(a<5)),fraction_lt_10ms=float(np.mean(a<10)),aggregation='pooled individual single-process controller calls'))
    pd.DataFrame(lr).to_csv(RES/'decision_latency_pooled_calls_v20.csv',index=False)
    # Effective configuration extracted from actual tasks + config
    cfg=json.load(open(ROOT/'code/cmfg_core_v20/config_v20.json'));anchors=json.load(open(RES/'selected_anchor_controllers_v20.json'))
    ec=[]
    for key,a in anchors.items():
      fam,scale=key.split('|')
      for k,v in a['params'].items():ec.append(dict(section='controller_anchor',family=fam,scale=scale,capability='all_matched',parameter=k,effective_value=v,source='selected_anchor_controllers_v20.json'))
    for section,keys in {'backup':['capacity','cost','concurrent_limit_per_type','activation_cost','activation_delay','reservation_cost_per_epoch'],'decision_process':['decisions_per_epoch','model_mismatch'],'reconfiguration':['review_interval','primary_review_trigger_mode','max_migrations','cooldown_epochs','migration_setup_work','migration_partial_loss_fraction','migration_cost']}.items():
      for k in keys:ec.append(dict(section=section,family='',scale='',capability='',parameter=k,effective_value=cfg[section][k],source='config_v20.json'))
    pd.DataFrame(ec).to_csv(RES/'effective_experimental_configuration_v20.csv',index=False)
    # Provenance
    prov=[]
    for name,df in [('CORE_MATCHED',core),('STATIC_TEST',static),('I_TEST',info),('ROBUSTNESS',rob),('SELECTION_SENSITIVITY',sel),('LATENCY_SINGLE_PROCESS',lat)]:prov.append(dict(dataset=name,rows=len(df),unique_task_hashes=df.task_signature_sha256.nunique(),all_fresh=bool(set(df.evidence_origin)=={'fresh_v20_regeneration'}),seed_min=int(df.seed.min()),seed_max=int(df.seed.max())))
    pd.DataFrame(prov).to_csv(RES/'fresh_evidence_provenance_v20.csv',index=False)
    print(json.dumps({'primary_rows':len(inf),'benchmark_rows':len(br),'cell_rows':len(cell),'information_rows':len(ir),'robustness_rows':len(rr),'selection_rows':len(sdf)}))
if __name__=='__main__':main()
