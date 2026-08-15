import copy, json, sys
from pathlib import Path
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from cmfg_core_v20.pomdp_env import POMDPCMFGEnv
CFG=json.loads((ROOT/'code/cmfg_core_v20/config_v20.json').read_text())

def make(cfg,scale='small'):
    return POMDPCMFGEnv(copy.deepcopy(cfg),scenario='compound',scale=scale,seed=987654,
        decisions_per_epoch=cfg['decision_process']['decisions_per_epoch'],
        model_mismatch=cfg['decision_process']['model_mismatch'],
        review_trigger_mode='shared_periodic',backup_assignment_mode='disabled')

def test_default_primary_horizon_behavior_is_unchanged():
    e=make(CFG)
    assert e.exogenous_design_horizon==e.horizon
    assert e.arrival_horizon==round(CFG['evaluation']['arrival_window_fraction']*e.horizon)
    assert e.clearance_horizon==e.horizon-e.arrival_horizon
    assert e._arrival_rate_at(e.arrival_horizon)==0.0

def test_clearance_override_freezes_arrival_and_exogenous_design_horizons():
    cfg=copy.deepcopy(CFG); h0=int(cfg['scales']['small']['horizon']); ha=round(.8*h0)
    cfg['scales']['small']['horizon']=round(1.4*h0)
    cfg.setdefault('evaluation',{})['arrival_horizon_override']=ha
    cfg['evaluation']['exogenous_design_horizon_override']=h0
    e=make(cfg)
    assert e.horizon==round(1.4*h0)
    assert e.exogenous_design_horizon==h0 and e.arrival_horizon==ha
    assert e.clearance_horizon==e.horizon-ha
    assert e._arrival_rate_at(ha)==0.0

def test_clearance_diagnostic_rows_complete_unique_and_paired():
    x=pd.read_csv(ROOT/'data/v20_stage1/CLEARANCE_SENSITIVITY.csv')
    assert len(x)==1080 and set(x.status)=={'PASS'} and x.task_signature_sha256.nunique()==len(x)
    assert set(x.clearance_level)=={'base','extended_20pct','extended_40pct'}
    g=x.groupby(['scale','regime','family','seed','clearance_level']).capability.nunique()
    assert g.eq(3).all()
    assert (x.arrival_horizon==x.groupby(['scale']).arrival_horizon.transform('first')).all()

def test_transfer_sensitivity_rows_complete_unique_and_one_factor():
    x=pd.read_csv(ROOT/'data/v20_stage1/TRANSFER_SENSITIVITY.csv')
    assert len(x)==840 and set(x.status)=={'PASS'} and x.task_signature_sha256.nunique()==len(x)
    expected={'baseline','activation_delay_0','activation_delay_3','capacity_80pct','capacity_120pct','activation_cost_50pct','activation_cost_200pct'}
    assert set(x.stress_id)==expected
    g=x.groupby(['scale','regime','family','seed']).stress_id.nunique()
    assert g.eq(7).all()

def test_secondary_summary_contracts():
    c=pd.read_csv(ROOT/'results/v20_stage1/clearance_horizon_sensitivity_summary_v20.csv')
    t=pd.read_csv(ROOT/'results/v20_stage1/transfer_parameter_sensitivity_summary_v20.csv')
    assert len(c)==576 and len(t)==384
    pooled=c[c.scope=='pooled_focal_cells']
    assert pooled.n_paired_units.eq(120).all()
    pooled_t=t[t.scope=='pooled_focal_cells']
    assert pooled_t.n_paired_units.eq(120).all()
    # The diagnostic conclusion must be traceable to computed values, not hard-coded prose.
    f=pooled[(pooled.comparison=='failure_minus_online')&(pooled.metric=='completion_fraction')].set_index('clearance_level')
    assert f.loc['base','mean_effect']<f.loc['extended_40pct','mean_effect']<0
