"""Derive the V20.1 scale-regime mechanism profiles from archived primary episodes.

No simulation or retuning is performed. The script pairs policy episodes by
(scale, regime, family, seed) and writes descriptive heterogeneity tables used in
Main Table 4 and Supplementary Tables S23-S24.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/v20_stage1/CORE_MATCHED.csv'
OUT=ROOT/'results/v20_stage1/mechanism_heterogeneity_v20.csv'
MAP=ROOT/'results/v20_stage1/managerial_decision_map_v20.csv'

KEY=['scale','regime','family','seed']
METRICS=['completion_fraction','horizon_censored_all_order_tardiness','cost_per_completed_work_unit',
         'remaining_work_per_arrived_order','mean_backlog','peak_backlog']

def profile(df, baseline, policy, label, exposure_col):
    a=df[df.capability.eq(baseline)][KEY+METRICS].copy()
    b=df[df.capability.eq(policy)][KEY+METRICS+[exposure_col,'repeated_work_per_arrived_order']].copy()
    x=a.merge(b,on=KEY,suffixes=('_baseline','_policy'),validate='one_to_one')
    x['transfer_exposure_per_100_orders']=100*x[exposure_col]/df[df.capability.eq(policy)].set_index(KEY).loc[pd.MultiIndex.from_frame(x[KEY]),'arrived_orders'].to_numpy()
    rows=[]
    scale_order=['small','medium','large']; regime_order=['normal','demand_shock','disruption','compound']
    for scale in scale_order:
        for regime in regime_order:
            g=x[(x.scale==scale)&(x.regime==regime)]
            rows.append({
                'contrast':label,'scale':scale,'regime':regime,
                'baseline_completion':g.completion_fraction_baseline.mean(),
                'policy_completion':g.completion_fraction_policy.mean(),
                'delta_completion':(g.completion_fraction_policy-g.completion_fraction_baseline).mean(),
                'delta_tardiness':(g.horizon_censored_all_order_tardiness_policy-g.horizon_censored_all_order_tardiness_baseline).mean(),
                'delta_cost_per_work':(g.cost_per_completed_work_unit_policy-g.cost_per_completed_work_unit_baseline).mean(),
                'delta_remaining_work':(g.remaining_work_per_arrived_order_policy-g.remaining_work_per_arrived_order_baseline).mean(),
                'delta_mean_backlog':(g.mean_backlog_policy-g.mean_backlog_baseline).mean(),
                'delta_peak_backlog':(g.peak_backlog_policy-g.peak_backlog_baseline).mean(),
                'transfer_exposure_per_100_orders':g.transfer_exposure_per_100_orders.mean(),
                'repeated_work_per_order':g.repeated_work_per_arrived_order.mean(),
                'n_paired_episodes':len(g),
            })
    return pd.DataFrame(rows)

df=pd.read_csv(RAW)
failure=profile(df,'online_assignment','failure_recomposition','Online to failure-triggered','provider_switches')
transfer=profile(df,'proactive_recomposition','backup_transfer','Proactive to transfer-only','backup_transfers')
out=pd.concat([failure,transfer],ignore_index=True)
OUT.parent.mkdir(parents=True,exist_ok=True)
out.to_csv(OUT,index=False,float_format='%.15g')

managerial=pd.DataFrame([
['Failure-triggered transfer','Tight capacity with demand shock or compound stress','High transfer exposure, migration setup/repeated work, rising backlog and remaining work','Gate transfer on verified destination slack, queue advantage and expected recovered work; otherwise keep/recover locally'],
['Failure-triggered transfer','Slack capacity with high baseline completion','Completion preserved and tardiness can fall despite transfers','Transfer can be enabled selectively when the destination has spare capacity and lower expected delay'],
['Transfer-only elastic capacity','Tight capacity with demand shock or compound stress','Large completion and tardiness gains; economic effect favourable in the observed small cells','Reserve finite backup for disrupted work and trigger it when projected continuity gain exceeds activation and migration burden'],
['Transfer-only elastic capacity','Slack capacity with completion already near one','Little completion headroom; only modest delay benefit and possible small cost premium','Use only for service-level protection or critical orders, not as a universal cost-saving action'],
['Combined elastic capacity','Mixed overflow and recovery demand','Controller determines whether capacity is consumed by new work or recovery','Separate eligibility, reservation and activation rules for overflow and recovery rather than using one undifferentiated backup pool'],
],columns=['mechanism','operating_condition','observed_pattern','conditional_platform_rule'])
managerial.to_csv(MAP,index=False)
print(f'Wrote {len(out)} mechanism rows to {OUT.relative_to(ROOT)}')
print(f'Wrote {len(managerial)} managerial rules to {MAP.relative_to(ROOT)}')
