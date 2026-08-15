from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results/v20_stage1';DATA=ROOT/'data/v20_stage1';CFG=json.load(open(ROOT/'code/cmfg_core_v20/config_v20.json'))
def test_primary_data_shape_and_freshness():
 x=pd.read_csv(DATA/'CORE_MATCHED.csv');assert len(x)==7560 and x.seed.nunique()==30 and (x.scale+'|'+x.regime).nunique()==12 and x.task_signature_sha256.nunique()==len(x) and set(x.evidence_origin)=={'fresh_v20_regeneration'}
def test_seven_capabilities_and_three_families():
 x=pd.read_csv(DATA/'CORE_MATCHED.csv');assert x.capability.nunique()==7 and x.family.nunique()==3
def test_matched_anchor_invariant():
 x=pd.read_csv(DATA/'CORE_MATCHED.csv');assert x.groupby(['family','scale']).params_json.nunique().max()==1
def test_primary_endpoint_contract():assert CFG['metric_contract_v20']['primary_endpoints']==['cost_per_completed_work_unit','completion_fraction','horizon_censored_all_order_tardiness','on_time_fulfillment_fraction']
def test_confirmatory_rows_and_holm():
 x=pd.read_csv(RES/'confirmatory_matched_inference_v20.csv');assert len(x)==72 and x.holm_p.notna().all() and ((x.holm_p>=x.raw_p-1e-12)&(x.holm_p<=1)).all()
def test_benchmark_is_labeled_noncausal():assert pd.read_csv(RES/'engineered_static_benchmark_inference_v20.csv').interpretation.str.contains('not a pure capability').all()
def test_cell_matrix_complete():assert len(pd.read_csv(RES/'cell_level_effects_v20.csv'))==864
def test_backup_modes_are_mechanistically_pure():
 x=pd.read_csv(DATA/'CORE_MATCHED.csv');o=x[x.capability=='backup_overflow'];t=x[x.capability=='backup_transfer'];assert (o.backup_transfers==0).all() and (t.backup_initial_assignments==0).all()
def test_backup_decomposition_report():
 x=pd.read_csv(RES/'backup_mechanism_decomposition_v20.csv');assert len(x)==9 and x[['initial_use_share','transfer_use_share']].notna().all().all()
def test_information_is_secondary_and_limited():assert pd.read_csv(RES/'information_inference_v20.csv').interpretation_scope.str.contains('secondary').all()
def test_robustness_is_exploratory():assert pd.read_csv(RES/'robustness_point_effects_v20.csv').exploratory.all()
def test_selection_sensitivity_complete():
 x=pd.read_csv(DATA/'SELECTION_SENSITIVITY.csv');assert len(x)==5040 and set(x.evidence_origin)=={'fresh_v20_regeneration'};assert pd.read_csv(RES/'selection_stability_summary_v20.csv')['count'].eq(36).all()
def test_latency_is_pooled_call_level():
 x=pd.read_csv(RES/'decision_latency_pooled_calls_v20.csv');assert len(x)==21 and x.aggregation.str.contains('pooled individual').all() and (x.calls>0).all()
def test_effective_config_extracted():
 x=pd.read_csv(RES/'effective_experimental_configuration_v20.csv');assert {'review_interval','primary_review_trigger_mode','capacity','activation_cost','decisions_per_epoch','model_mismatch'}.issubset(set(x.parameter))
def test_no_scenario_in_policy_observation_code():
 src=(ROOT/'code/cmfg_core_v20/pomdp_env.py').read_text();segment=src[src.index('def observe'):src.index('def latent_state_snapshot')];assert 'experimental_scenario_family' not in segment
def test_pomdp_state_contract():
 raw=json.dumps(CFG);assert 'remaining_scheduled_failure_events' in raw and CFG['policy_observation']['include_experimental_scenario_label'] is False and CFG['version'].startswith('20.')
def test_deterministic_inference():assert json.load(open(RES/'deterministic_inference_check_v20.json'))['status']=='PASS'
def test_all_key_numeric_results_finite():
 for f in ['confirmatory_matched_inference_v20.csv','cell_level_effects_v20.csv','information_inference_v20.csv','backup_mechanism_decomposition_v20.csv','decision_latency_pooled_calls_v20.csv']:
  a=pd.read_csv(RES/f).select_dtypes(include=[np.number]).to_numpy();assert np.isfinite(a).all(),f
def test_provenance_all_fresh_unique():
 x=pd.read_csv(RES/'fresh_evidence_provenance_v20.csv');assert x.all_fresh.all() and (x.rows==x.unique_task_hashes).all()
def test_protocol_hash():
 p=json.load(open(RES/'V20_FROZEN_PROTOCOL.json'));h=p.pop('protocol_sha256');assert hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()==h
