import copy,json,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from cmfg_core_v20.pomdp_env import POMDPCMFGEnv,Operation,Order
from cmfg_core_v20.controllers_v20 import V20ControllerPolicy
from cmfg_core_v20.information_boundary import InformationBoundaryAdapter
CFG=json.loads((ROOT/'code/cmfg_core_v20/config_v20.json').read_text())

def env(seed=220001,scenario='compound',scale='small',mode='disabled'):
 return POMDPCMFGEnv(copy.deepcopy(CFG),scenario=scenario,scale=scale,seed=seed,decisions_per_epoch=CFG['decision_process']['decisions_per_epoch'],model_mismatch=CFG['decision_process']['model_mismatch'],review_trigger_mode='shared_periodic',backup_assignment_mode=mode)
def run(e,cap='failure_recomposition'):
 p=V20ControllerPolicy('myopic',cap)
 while not e.done:
  o=e.observe();e.step(p.choose(e,o,e.action_mask(o)))
 return e.summary()
def test_release_and_metadata_clean():
 raw=json.dumps(CFG);assert CFG['version'].startswith('20.');assert 'V12' not in raw and '17.0-stage1' not in raw and 'proactive_plus_wait' not in raw
def test_latent_state_is_complete_and_information_state_separate():
 e=env();s=e.latent_state_snapshot();i=e.information_state_snapshot();assert 'remaining_scheduled_failure_events' in s;assert 'latent_shock_parameters' in s;assert 'belief_state' not in s;assert 'belief_state' in i;assert 'scheduled_failure_plan' not in e.simulator_audit_state();assert s['arrival_horizon']==round(.8*e.horizon);assert s['clearance_horizon']==e.horizon-s['arrival_horizon'];assert 'environment_observation_delay_buffer' in s['providers'][0];assert 'provider_measurement_history' not in i
def test_arrivals_are_online_and_reward_reference_is_ex_ante():
 e=env();assert not hasattr(e,'planned_arrivals') and not hasattr(e,'planned_total_arrivals');assert e.expected_arrival_reference>0;assert 'ex-ante arrival reference' in e.config['objective']['normalization'];assert e._arrival_rate_at(e.arrival_horizon)==0.0
 rate=float(e.scale_cfg['base_arrival_rate'])
 if not e.config['scenarios'][e.scenario].get('demand_shock',False):assert e.expected_arrival_reference==pytest.approx(rate*e.arrival_horizon)
def test_policy_observation_strictly_excludes_scenario_and_future_state():
 e=env();o=e.observe();txt=json.dumps(o).lower();assert 'scenario' not in txt and 'shock_start' not in txt and 'failure_plan' not in txt and 'true_health' not in txt
 for b in ['approximate_belief','current_observation','no_prognostic_condition']:
  t=json.dumps(InformationBoundaryAdapter(b).transform(e,o)).lower();assert 'scenario' not in t and 'failure_plan' not in t and 'shock_start' not in t
def test_full_latent_boundary_alone_can_access_health():
 e=env();o=e.observe();x=InformationBoundaryAdapter('latent_state_access').transform(e,o);assert all('true_health' in r for r in x['providers'])
def test_crn_identical_actions_identical_outcomes():
 a,b=env(220011),env(220011)
 while not a.done:
  oa,ob=a.observe(),b.observe();ma,mb=a.action_mask(oa),b.action_mask(ob);assert ma==mb;x=next(i for i,v in enumerate(ma) if v);a.step(x);b.step(x)
 for k in ['total_cost','completed_orders','remaining_work','failure_events','horizon_censored_all_order_tardiness']:assert a.summary()[k]==pytest.approx(b.summary()[k])
def test_state_sufficiency_one_step_clone():
 e=env(220021);p=V20ControllerPolicy('myopic','online_assignment');o=e.observe();a=p.choose(e,o,e.action_mask(o));c=copy.deepcopy(e);r1=e.step(a);r2=c.step(a);assert r1[1:3]==pytest.approx(r2[1:3]);assert e.latent_state_snapshot()==c.latent_state_snapshot()
def test_work_conservation_episode():
 e=env(220031);run(e);original=sum(op.work for q in e.orders.values() for op in q.operations);productive=sum(op.cumulative_productive_work for q in e.orders.values() for op in q.operations);remaining=sum(op.remaining for q in e.orders.values() for op in q.operations);repeated=sum(op.repeated_work_added for q in e.orders.values() for op in q.operations);setup=e.config['reconfiguration']['migration_setup_work']*sum(op.migrations for q in e.orders.values() for op in q.operations);assert original+repeated+setup==pytest.approx(productive+remaining,abs=1e-7)
def test_precedence_at_every_decision():
 e=env(220041);p=V20ControllerPolicy('myopic','failure_recomposition')
 while not e.done:
  o=e.observe();cur=o.get('current_operation')
  if cur and cur['op_index']>0:assert e.orders[cur['order_id']].operations[cur['op_index']-1].remaining<=1e-9
  e.step(p.choose(e,o,e.action_mask(o)))
def test_fifo_ready_queue():
 e=env();e.ready.clear();a=Operation(1,0,0,1,1,20,True,next_decision_time=e.time);b=Operation(2,0,0,1,1,20,True,next_decision_time=e.time);e.ready=[a,b];assert e._pop_focal_operation() is a and e._focal_operation() is b
def test_capacity_and_backup_concurrency():
 e=env(220051,mode='combined');run(e,'backup_combined');assert all(p.utilization<=1+1e-9 for p in e.providers);assert all(len(p.queue)<=e.config['backup']['concurrent_limit_per_type'] for p in e.backup_pools)
def test_failure_release_and_repair():
 e=env(220061,scenario='normal');e.ready.clear();p=e.providers[0];a=Operation(1,0,p.service_type,2,2,50,True,assigned_provider=p.id);b=Operation(2,0,p.service_type,2,2,50,False,assigned_provider=p.id);p.queue=[a,b];p.workload=4;e._trigger_failure(p,3,'test');assert a in e.ready and a.assigned_provider is None and b in p.queue
 for n in [2,1,0]:e._advance_providers();assert p.recovery_remaining==n
 assert p.available
def test_migration_equation_and_cost():
 e=env();e.ready.clear();p0,p1=e._provider_candidates(0);op=Operation(1,0,0,5,3,99,True,assigned_provider=p0.id,processed_since_assignment=2);p0.queue=[op];p0.workload=3;before=op.remaining;cost,event=e._assign_provider(op,p1);c=e.config['reconfiguration'];assert op.remaining==pytest.approx(before+c['migration_setup_work']+c['migration_partial_loss_fraction']*2);assert cost==pytest.approx(c['migration_cost']) and 'switch' in event
def test_cooldown_and_cap_mask():
 e=env();e.ready.clear();c=e._provider_candidates(0);op=Operation(1,0,0,2,2,50,True,assigned_provider=c[0].id,next_decision_time=e.time,cooldown=2);c[0].queue=[op];e.ready=[op];m=e.action_mask(e.observe());assert m[0] and not m[1]
 op.cooldown=0;op.migrations=e.config['reconfiguration']['max_migrations'];m=e.action_mask(e.observe());assert m[0] and not m[1]
def test_backup_modes_exactly_separate_initial_and_transfer():
 for mode,initial,transfer in [('overflow_only',True,False),('transfer_only',False,True),('combined',True,True),('disabled',False,False)]:
  e=env(mode=mode);e.ready.clear();op=Operation(1,0,0,2,2,50,True,next_decision_time=e.time);e.ready=[op];assert e.action_mask(e.observe())[e.ACTION_BACKUP] is initial
  e.ready.clear();p=e._provider_candidates(0)[0];op=Operation(2,0,0,2,2,50,True,assigned_provider=p.id,next_decision_time=e.time);p.queue=[op];e.ready=[op];assert e.action_mask(e.observe())[e.ACTION_BACKUP] is transfer
def test_backup_activation_accounting():
 e=env(mode='combined');e.ready.clear();op=Operation(1,0,0,2,2,50,True,next_decision_time=e.time);e._assign_backup(op);assert e.backup_initial_assignments==1 and e.backup_transfers==0
 e2=env(mode='combined');e2.ready.clear();p=e2._provider_candidates(0)[0];op=Operation(2,0,0,2,2,50,True,assigned_provider=p.id,next_decision_time=e2.time);p.queue=[op];e2._assign_backup(op);assert e2.backup_initial_assignments==0 and e2.backup_transfers==1
def test_activation_delay_prevents_early_work():
 e=env(mode='overflow_only');e.ready.clear();op=Operation(0,0,0,2,2,50,True,next_decision_time=e.time);e.orders={0:Order(0,0,50,[op])};e.arrived_orders=1;e.config['backup']['activation_delay']=2;e._assign_backup(op);before=op.remaining;e._advance_providers();assert op.remaining==pytest.approx(before)
def test_cost_ledger_reconciles():
 e=env(220071);s=run(e);assert s['objective_raw_financial_cost']==pytest.approx(s['total_cost'],rel=1e-9,abs=1e-9)
def test_manual_single_operation():
 e=env(220081,scenario='normal');e.orders.clear();e.ready.clear();e.arrived_orders=1;e.next_order_id=1
 for p in e.providers:p.queue=[];p.workload=0;p.available=True;p.capacity=1;p.true_health=1
 op=Operation(0,0,0,1,1,10,True,next_decision_time=e.time);q=Order(0,e.time,10,[op]);e.orders[0]=q;e.ready=[op];slot=next(i for i,v in enumerate(e.action_mask(e.observe())[:4]) if v);e.step(slot)
 while e.time==0 and not e.done:
  m=e.action_mask(e.observe());e.step(next(i for i,v in enumerate(m) if v))
 assert q.completed and op.remaining==pytest.approx(0)
def test_no_noise_measurement_conformance():
 e=env();e.config['observation'].update(health_proxy_noise_sd=0,measurement_missing_probability=0,measurement_delay_max=0);e._provider_obs_cache_time=-1;e._refresh_provider_observations();assert all(r['health_proxy']==pytest.approx(p.true_health) for p,r in zip(e.providers,e._provider_obs_cache))
def test_matched_task_contract():
 import pandas as pd
 x=pd.read_csv(ROOT/'data/v20_stage1/CORE_MATCHED.csv');assert x.groupby(['family','scale']).params_json.nunique().max()==1;assert set(x.evidence_origin)=={'fresh_v20_regeneration'};assert x.task_signature_sha256.nunique()==len(x)
