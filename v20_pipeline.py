from __future__ import annotations
from pathlib import Path
import argparse,datetime,hashlib,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;TASK=ROOT/'tasks_v20';DATA=ROOT/'data/v20_stage1';RES=ROOT/'results/v20_stage1'
for p in (TASK,DATA,RES):p.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'code/cmfg_core_v20/config_v20.json').read_text());V=CFG['validation_v20']
SCALES=['small','medium','large'];REGIMES=['normal','demand_shock','disruption','compound'];CELLS=[(s,r) for s in SCALES for r in REGIMES]
FAMILIES=['myopic','reliability_slack','bounded_assignment_search']
CORE_CAPS=['static_matched','online_assignment','failure_recomposition','proactive_recomposition']
ALL_CAPS=CORE_CAPS+['backup_overflow','backup_transfer','backup_combined']
BOUNDARIES=['latent_state_access','approximate_belief','current_observation','no_prognostic_condition']
REF={'cost_per_completed_work_unit':2.5,'horizon_censored_all_order_tardiness':80.0,'remaining_work_per_arrived_order':8.0,'provider_switches_per_100_orders':100.0,'repeated_work_per_arrived_order':2.0}

def cap_backup_mode(cap):
    return {'backup_overflow':'overflow_only','backup_transfer':'transfer_only','backup_combined':'combined'}.get(cap,'disabled')
def dump(name,rows):
    (TASK/name).write_text('\n'.join(json.dumps(x,sort_keys=True,separators=(',',':')) for x in rows)+'\n')
def params_library(family):
    base={
      'myopic':dict(w_cost=.28,w_delay=.30,w_risk=.24,w_util=.08,w_migration=.20,w_future=.15,w_slack=.25,net_gain_threshold=.00,risk_threshold=.00,hysteresis=.00,plan_ops=3),
      'reliability_slack':dict(w_cost=.18,w_delay=.24,w_risk=.38,w_util=.08,w_migration=.24,w_future=.12,w_slack=.42,net_gain_threshold=.04,risk_threshold=.04,hysteresis=.04,plan_ops=3),
      'bounded_assignment_search':dict(w_cost=.24,w_delay=.31,w_risk=.25,w_util=.06,w_migration=.24,w_future=.30,w_slack=.25,net_gain_threshold=.04,risk_threshold=.04,hysteresis=.04,plan_ops=3),
    }[family]
    variants=[{},dict(w_cost=.14,w_delay=.42,w_risk=.30,w_migration=.35,net_gain_threshold=.08,risk_threshold=.08,hysteresis=.08),dict(w_cost=.40,w_delay=.20,w_risk=.18,w_migration=.20,net_gain_threshold=0,risk_threshold=0,hysteresis=.02),dict(w_cost=.20,w_delay=.28,w_risk=.48,w_migration=.50,net_gain_threshold=.14,risk_threshold=.12,hysteresis=.12)]
    return [{**base,**v} for v in variants]
def static_candidates(n):
    t=CFG['provider_templates'][:n];cap=np.array([x['capacity'] for x in t]);rel=np.array([x['capacity']*x['base_reliability']**4/(x['base_cost']**.55*x['stress_sensitivity']**.35) for x in t]);rng=np.random.default_rng(2001+n)
    return [('equal',np.ones(n)/n),('capacity_balanced',cap/cap.sum()),('reliability_capacity',rel/rel.sum()),('diversified_low',rng.dirichlet(np.ones(n)*.8)),('diversified_high',rng.dirichlet(np.ones(n)*2.0))]
def dims(df):
    z=pd.DataFrame(index=df.index);z['cost']=np.clip(df.cost_per_completed_work_unit/REF['cost_per_completed_work_unit'],0,3);z['delivery']=.5*np.clip(df.horizon_censored_all_order_tardiness/REF['horizon_censored_all_order_tardiness'],0,2)+.5*np.clip(1-df.on_time_rate_completed,0,1);z['continuity']=.5*np.clip(1-df.completion_fraction,0,1)+.5*np.clip(df.remaining_work_per_arrived_order/REF['remaining_work_per_arrived_order'],0,2);z['intervention']=.5*np.clip(df.provider_switches_per_100_orders/REF['provider_switches_per_100_orders'],0,2)+.5*np.clip(df.repeated_work_per_arrived_order/REF['repeated_work_per_arrived_order'],0,2);return z
def rank(df,groups):
    cols=['cost_per_completed_work_unit','completion_fraction','horizon_censored_all_order_tardiness','on_time_rate_completed','remaining_work_per_arrived_order','provider_switches_per_100_orders','repeated_work_per_arrived_order'];m=df.groupby(groups,as_index=False)[cols].mean();m['selection_loss']=dims(m).mean(1);return m.sort_values(groups[:-1]+['selection_loss'])
def freeze_protocol():
    protocol={'version':'V20-stage1','frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_estimand':'M_theta family indexed by scale and scenario; hidden exogenous schedule included in latent state','matched_chain':ALL_CAPS,'anchor_rule':'one vector per family x scale selected on planning/validation using only core capabilities and frozen across all seven capabilities','controller_families':FAMILIES,'primary_endpoints':CFG['metric_contract_v20']['primary_endpoints'],'fresh_test_seeds':V['fresh_test_seeds'],'planning_seeds':V['planning_seeds'],'validation_seeds':V['validation_seeds'],'cells':CELLS,'no_cached_rows':True,'static_external_benchmarks':'reported separately; not interpreted as capability effects','backup_ablation':['overflow_only','transfer_only','combined'],'primary_inference':'paired fresh master seeds; Holm within each contrast over 4 endpoints x 3 controller families'}
    raw=json.dumps(protocol,sort_keys=True,separators=(',',':')).encode();protocol['protocol_sha256']=hashlib.sha256(raw).hexdigest();(RES/'V20_FROZEN_PROTOCOL.json').write_text(json.dumps(protocol,indent=2));return protocol

def design():
    protocol=freeze_protocol();rows=[]
    for scale in SCALES:
      for name,shares in static_candidates(CFG['scales'][scale]['providers_per_type']):
       for regime in REGIMES:
        for seed in V['planning_seeds']:rows.append(dict(exp='S_PLAN',candidate=name,scale=scale,regime=regime,seed=seed,kind='static',static_plan={'mode':'optimized_shares','provider_shares':shares.tolist()},backup_mode='disabled'))
    dump('S_PLAN.jsonl',rows)
    rows=[]
    for fam in FAMILIES:
      for cid,p in enumerate(params_library(fam)):
       for cap in CORE_CAPS:
        for scale,regime in CELLS:
         for seed in V['planning_seeds']:rows.append(dict(exp='C_PLAN',family=fam,capability=cap,candidate_id=cid,scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=p,backup_mode='disabled',review_trigger_mode='shared_periodic'))
    dump('C_PLAN.jsonl',rows);(RES/'controller_candidates_v20.json').write_text(json.dumps({f:params_library(f) for f in FAMILIES},indent=2));(RES/'static_candidates_v20.json').write_text(json.dumps({s:[{'name':n,'shares':x.tolist()} for n,x in static_candidates(CFG['scales'][s]['providers_per_type'])] for s in SCALES},indent=2));print({'S_PLAN':sum(1 for _ in open(TASK/'S_PLAN.jsonl')),'C_PLAN':len(rows),'protocol_sha256':protocol['protocol_sha256']})
def validation_tasks():
    sp=pd.read_csv(DATA/'S_PLAN.csv');sr=rank(sp,['scale','candidate']);sr.to_csv(RES/'static_planning_rank_v20.csv',index=False);defs=json.loads((RES/'static_candidates_v20.json').read_text());rows=[]
    for scale in SCALES:
      names=sr[sr.scale==scale].nsmallest(3,'selection_loss').candidate.tolist();lookup={x['name']:x['shares'] for x in defs[scale]}
      for name in names:
       for regime in REGIMES:
        for seed in V['validation_seeds']:rows.append(dict(exp='S_VAL',candidate=name,scale=scale,regime=regime,seed=seed,kind='static',static_plan={'mode':'optimized_shares','provider_shares':lookup[name]},backup_mode='disabled'))
    dump('S_VAL.jsonl',rows)
    cp=pd.read_csv(DATA/'C_PLAN.csv');ar=rank(cp,['family','scale','candidate_id']);ar.to_csv(RES/'anchor_planning_rank_v20.csv',index=False);rows=[];lib=json.loads((RES/'controller_candidates_v20.json').read_text())
    for (fam,scale),g in ar.groupby(['family','scale']):
      for cid in g.nsmallest(2,'selection_loss').candidate_id.astype(int):
       for cap in CORE_CAPS:
        for regime in REGIMES:
         for seed in V['validation_seeds']:rows.append(dict(exp='C_VAL',family=fam,capability=cap,candidate_id=int(cid),scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=lib[fam][int(cid)],backup_mode='disabled',review_trigger_mode='shared_periodic'))
    dump('C_VAL.jsonl',rows);print({'S_VAL':sum(1 for _ in open(TASK/'S_VAL.jsonl')),'C_VAL':len(rows)})
def bootstrap_selection(cv,B=200):
    rng=np.random.default_rng(202020);out=[];eps=['cost_per_completed_work_unit','completion_fraction','horizon_censored_all_order_tardiness','on_time_rate_completed','remaining_work_per_arrived_order','provider_switches_per_100_orders','repeated_work_per_arrived_order']
    for (fam,scale),g in cv.groupby(['family','scale']):
      seeds=np.array(sorted(g.seed.unique()));cands=sorted(g.candidate_id.unique());ag=g.groupby(['candidate_id','seed'],as_index=False)[eps].mean();counts={}
      for _ in range(B):
        draw=rng.choice(seeds,len(seeds),replace=True);rows=[]
        for c in cands:
          x=ag[ag.candidate_id==c].set_index('seed').loc[draw][eps].mean().to_dict();x['candidate_id']=c;rows.append(x)
        m=pd.DataFrame(rows);m['loss']=dims(m).mean(1);win=int(m.loc[m.loss.idxmin(),'candidate_id']);counts[win]=counts.get(win,0)+1
      for c,n in counts.items():out.append(dict(family=fam,scale=scale,candidate_id=c,selection_frequency=n/B))
    return pd.DataFrame(out)
def test_tasks():
    sv=pd.read_csv(DATA/'S_VAL.csv');sr=rank(sv,['scale','candidate']);sr.to_csv(RES/'static_validation_rank_v20.csv',index=False);defs=json.loads((RES/'static_candidates_v20.json').read_text());sel_static={}
    for scale in SCALES:
      r=sr[sr.scale==scale].iloc[0];name=str(r.candidate);shares=next(x['shares'] for x in defs[scale] if x['name']==name);sel_static[scale]={'candidate':name,'shares':shares,'validation_loss':float(r.selection_loss)}
    (RES/'selected_static_v20.json').write_text(json.dumps(sel_static,indent=2))
    cv=pd.read_csv(DATA/'C_VAL.csv');ar=rank(cv,['family','scale','candidate_id']);ar.to_csv(RES/'anchor_validation_rank_v20.csv',index=False);lib=json.loads((RES/'controller_candidates_v20.json').read_text());anchors={}
    for (fam,scale),g in ar.groupby(['family','scale']):
      r=g.iloc[0];cid=int(r.candidate_id);anchors[f'{fam}|{scale}']={'candidate_id':cid,'params':lib[fam][cid],'validation_loss':float(r.selection_loss)}
    (RES/'selected_anchor_controllers_v20.json').write_text(json.dumps(anchors,indent=2));bootstrap_selection(cv).to_csv(RES/'anchor_selection_uncertainty_v20.csv',index=False)
    rows=[]
    for fam in FAMILIES:
      for scale,regime in CELLS:
       a=anchors[f'{fam}|{scale}']
       for cap in ALL_CAPS:
        for seed in V['fresh_test_seeds']:rows.append(dict(exp='CORE_MATCHED',method=f'{fam}|{cap}',family=fam,capability=cap,scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=a['params'],anchor_candidate_id=a['candidate_id'],backup_mode=cap_backup_mode(cap),review_trigger_mode='shared_periodic'))
    dump('CORE_MATCHED.jsonl',rows)
    rows=[]
    for scale,regime in CELLS:
      n=CFG['scales'][scale]['providers_per_type'];cand={name:shares.tolist() for name,shares in static_candidates(n)};choices=['capacity_balanced','reliability_capacity',sel_static[scale]['candidate']]
      for name in dict.fromkeys(choices):
       for seed in V['fresh_test_seeds']:rows.append(dict(exp='STATIC_TEST',method=f'static|{name}',candidate=name,scale=scale,regime=regime,seed=seed,kind='static',static_plan={'mode':'optimized_shares','provider_shares':cand[name]},backup_mode='disabled'))
    dump('STATIC_TEST.jsonl',rows);print({'CORE_MATCHED':sum(1 for _ in open(TASK/'CORE_MATCHED.jsonl')),'STATIC_TEST':len(rows)})
def info_design():
    rows=[];lib=params_library('reliability_slack')
    for b in BOUNDARIES:
      for cid,p in enumerate(lib):
       for scale,regime in CELLS:
        for seed in V['planning_seeds']:rows.append(dict(exp='I_PLAN',boundary=b,library_id=cid,family='reliability_slack',capability='proactive_recomposition',scale=scale,regime=regime,seed=seed,kind='controller',params=p,backup_mode='disabled',review_trigger_mode='shared_periodic'))
    dump('I_PLAN.jsonl',rows);print({'I_PLAN':len(rows)})
def info_validation():
    ip=pd.read_csv(DATA/'I_PLAN.csv');rr=rank(ip,['boundary','scale','library_id']);rr.to_csv(RES/'information_planning_rank_v20.csv',index=False);lib=params_library('reliability_slack');rows=[]
    for (b,scale),g in rr.groupby(['boundary','scale']):
      for cid in g.nsmallest(2,'selection_loss').library_id.astype(int):
       for regime in REGIMES:
        for seed in V['validation_seeds']:rows.append(dict(exp='I_VAL',boundary=b,library_id=int(cid),family='reliability_slack',capability='proactive_recomposition',scale=scale,regime=regime,seed=seed,kind='controller',params=lib[int(cid)],backup_mode='disabled',review_trigger_mode='shared_periodic'))
    dump('I_VAL.jsonl',rows);print({'I_VAL':len(rows)})
def info_test():
    iv=pd.read_csv(DATA/'I_VAL.csv');rr=rank(iv,['boundary','scale','library_id']);rr.to_csv(RES/'information_validation_rank_v20.csv',index=False);lib=params_library('reliability_slack');selected={};rows=[]
    for (b,scale),g in rr.groupby(['boundary','scale']):
      r=g.iloc[0];cid=int(r.library_id);selected[f'{b}|{scale}']={'library_id':cid,'params':lib[cid],'validation_loss':float(r.selection_loss)}
      for regime in REGIMES:
       for seed in V['information_test_seeds']:rows.append(dict(exp='I_TEST',boundary=b,library_id=cid,family='reliability_slack',capability='proactive_recomposition',scale=scale,regime=regime,seed=seed,kind='controller',params=lib[cid],backup_mode='disabled',review_trigger_mode='shared_periodic'))
    (RES/'selected_information_library_v20.json').write_text(json.dumps(selected,indent=2));dump('I_TEST.jsonl',rows);print({'I_TEST':len(rows)})
def robustness_tasks():
    anchors=json.loads((RES/'selected_anchor_controllers_v20.json').read_text());points=[('R01','small','normal',{'demand.due_base':10.0}),('R02','small','compound',{'demand.shock_multiplier':[1.9,2.3]}),('R03','medium','demand_shock',{'demand.due_base':9.0}),('R04','medium','disruption',{'__rec__':1.5}),('R05','large','compound',{'latent_dynamics.failure_base_hazard':.0015}),('R06','large','normal',{'__cap__':.85}),('R07','medium','compound',{'reconfiguration.migration_setup_work':1.0}),('R08','large','demand_shock',{'backup.activation_delay':3,'backup.activation_cost':1.5})];rows=[]
    for pid,scale,regime,o in points:
      a=anchors[f'reliability_slack|{scale}']
      for cap in ALL_CAPS:
       for seed in V['robustness_test_seeds']:rows.append(dict(exp='ROBUSTNESS',point_id=pid,method=cap,family='reliability_slack',capability=cap,scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=a['params'],backup_mode=cap_backup_mode(cap),review_trigger_mode='shared_periodic',overrides=o))
    dump('ROBUSTNESS.jsonl',rows);(RES/'robustness_design_v20.json').write_text(json.dumps(points,indent=2));print({'ROBUSTNESS':len(rows)})
def selection_sensitivity_tasks():
    ar=pd.read_csv(RES/'anchor_validation_rank_v20.csv');lib=json.loads((RES/'controller_candidates_v20.json').read_text());rows=[]
    for (fam,scale),g in ar.groupby(['family','scale']):
      for cid in g.nsmallest(2,'selection_loss').candidate_id.astype(int):
       for cap in ALL_CAPS:
        for regime in REGIMES:
         for seed in V['selection_sensitivity_seeds']:rows.append(dict(exp='SELECTION_SENSITIVITY',family=fam,capability=cap,candidate_id=int(cid),scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=lib[fam][int(cid)],backup_mode=cap_backup_mode(cap),review_trigger_mode='shared_periodic'))
    dump('SELECTION_SENSITIVITY.jsonl',rows);print({'SELECTION_SENSITIVITY':len(rows)})
def latency_tasks():
    anchors=json.loads((RES/'selected_anchor_controllers_v20.json').read_text());rows=[];seed=V['latency_benchmark_seed']
    for fam in FAMILIES:
      for cap in ALL_CAPS:
       for scale,regime in CELLS:
        a=anchors[f'{fam}|{scale}'];rows.append(dict(exp='LATENCY_SINGLE_PROCESS',family=fam,capability=cap,scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=a['params'],anchor_candidate_id=a['candidate_id'],backup_mode=cap_backup_mode(cap),review_trigger_mode='shared_periodic'))
    dump('LATENCY_SINGLE_PROCESS.jsonl',rows);print({'LATENCY_SINGLE_PROCESS':len(rows)})
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['design','validation','test','info_design','info_validation','info_test','robustness','selection_sensitivity','latency']);z=a.parse_args();globals()[{'validation':'validation_tasks','test':'test_tasks','robustness':'robustness_tasks','selection_sensitivity':'selection_sensitivity_tasks','latency':'latency_tasks'}.get(z.command,z.command)]()
