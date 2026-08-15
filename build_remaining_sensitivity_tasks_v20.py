from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'code/cmfg_core_v20/config_v20.json').read_text())
V=CFG['validation_v20']
anchors=json.loads((ROOT/'results/v20_stage1/selected_anchor_controllers_v20.json').read_text())
scales=['small','large']; regimes=['demand_shock','compound']
families=['myopic','reliability_slack','bounded_assignment_search']
base_h={s:int(CFG['scales'][s]['horizon']) for s in scales}

def dump(name, rows):
    p=ROOT/'tasks_v20'/name
    p.write_text('\n'.join(json.dumps(r,sort_keys=True,separators=(',',':')) for r in rows)+'\n')
    print(name,len(rows))

rows=[]
for fam in families:
  for scale in scales:
    a=anchors[f'{fam}|{scale}']
    H0=base_h[scale]; HA=round(0.8*H0)
    for regime in regimes:
      for seed in V['fresh_test_seeds'][:10]:
        for clearance_level,total_factor in [('base',1.0),('extended_20pct',1.2),('extended_40pct',1.4)]:
          H=int(round(H0*total_factor))
          ov={f'scales.{scale}.horizon':H,'evaluation.arrival_horizon_override':HA,'evaluation.exogenous_design_horizon_override':H0}
          for capability,backup_mode in [('online_assignment','disabled'),('failure_recomposition','disabled'),('backup_transfer','transfer_only')]:
            rows.append(dict(exp='CLEARANCE_SENSITIVITY',family=fam,capability=capability,scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=a['params'],anchor_candidate_id=a['candidate_id'],backup_mode=backup_mode,review_trigger_mode='shared_periodic',clearance_level=clearance_level,total_horizon=H,arrival_horizon=HA,base_design_horizon=H0,overrides=ov))
dump('CLEARANCE_SENSITIVITY.jsonl',rows)

stress=[
 ('baseline',{}),
 ('activation_delay_0',{'backup.activation_delay':0}),
 ('activation_delay_3',{'backup.activation_delay':3}),
 ('capacity_80pct',{'backup.capacity':CFG['backup']['capacity']*0.8}),
 ('capacity_120pct',{'backup.capacity':CFG['backup']['capacity']*1.2}),
 ('activation_cost_50pct',{'backup.activation_cost':CFG['backup']['activation_cost']*0.5}),
 ('activation_cost_200pct',{'backup.activation_cost':CFG['backup']['activation_cost']*2.0}),
]
rows=[]
for fam in families:
  for scale in scales:
    a=anchors[f'{fam}|{scale}']
    for regime in regimes:
      for seed in V['robustness_test_seeds']:
        for stress_id,ov in stress:
          rows.append(dict(exp='TRANSFER_SENSITIVITY',family=fam,capability='backup_transfer',scale=scale,regime=regime,seed=seed,kind='controller',boundary='current_observation',params=a['params'],anchor_candidate_id=a['candidate_id'],backup_mode='transfer_only',review_trigger_mode='shared_periodic',stress_id=stress_id,overrides=ov))
dump('TRANSFER_SENSITIVITY.jsonl',rows)
