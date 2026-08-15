from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/v20_stage1'; RES=ROOT/'results/v20_stage1'; RES.mkdir(parents=True,exist_ok=True)
RNG=np.random.default_rng(20260727)
METRICS=['completion_fraction','horizon_censored_all_order_tardiness','cost_per_completed_work_unit','remaining_work_per_arrived_order','mean_backlog','repeated_work_per_arrived_order','provider_switches_per_100_orders','backup_transfers']

def bootstrap_mean(x,B=5000):
    x=np.asarray(x,float); n=len(x)
    boots=np.mean(RNG.choice(x,(B,n),replace=True),axis=1)
    return float(np.mean(x)),float(np.quantile(boots,.025)),float(np.quantile(boots,.975))

clear=pd.read_csv(DATA/'CLEARANCE_SENSITIVITY.csv')
# Paired contrasts within family-scale-regime-seed-clearance.
keys=['family','scale','regime','seed','clearance_level','total_horizon','arrival_horizon']
rows=[]
for comp,A,B in [('failure_minus_online','online_assignment','failure_recomposition'),('transfer_minus_online','online_assignment','backup_transfer'),('transfer_minus_failure','failure_recomposition','backup_transfer')]:
    a=clear[clear.capability==A].set_index(keys)
    b=clear[clear.capability==B].set_index(keys)
    common=a.index.intersection(b.index)
    for metric in METRICS:
        d=(b.loc[common,metric]-a.loc[common,metric]).rename('effect').reset_index()
        for group_cols,scope in [(['clearance_level'],'pooled_focal_cells'),(['clearance_level','scale','regime'],'cell'),(['clearance_level','family'],'family')]:
            for gvals,g in d.groupby(group_cols):
                if not isinstance(gvals,tuple): gvals=(gvals,)
                m,lo,hi=bootstrap_mean(g.effect)
                r={'comparison':comp,'policy_A':A,'policy_B':B,'metric':metric,'scope':scope,'n_paired_units':len(g),'mean_effect':m,'ci_low':lo,'ci_high':hi}
                r.update(dict(zip(group_cols,gvals)));rows.append(r)
clear_sum=pd.DataFrame(rows)
clear_sum.to_csv(RES/'clearance_horizon_sensitivity_summary_v20.csv',index=False)

# Absolute means for transparency.
abs_rows=[]
for group, g in clear.groupby(['capability','clearance_level','scale','regime']):
    r=dict(zip(['capability','clearance_level','scale','regime'],group));r['n']=len(g)
    for m in METRICS:r[m]=g[m].mean()
    abs_rows.append(r)
pd.DataFrame(abs_rows).to_csv(RES/'clearance_horizon_absolute_means_v20.csv',index=False)

trans=pd.read_csv(DATA/'TRANSFER_SENSITIVITY.csv')
keys=['family','scale','regime','seed']
base=trans[trans.stress_id=='baseline'].set_index(keys)
rows=[]
for stress in sorted(set(trans.stress_id)-{'baseline'}):
    x=trans[trans.stress_id==stress].set_index(keys); common=base.index.intersection(x.index)
    for metric in METRICS:
        d=(x.loc[common,metric]-base.loc[common,metric]).rename('effect').reset_index()
        for group_cols,scope in [([], 'pooled_focal_cells'),(['scale','regime'],'cell'),(['family'],'family')]:
            groups=[((),d)] if not group_cols else d.groupby(group_cols)
            for gvals,g in groups:
                if not isinstance(gvals,tuple):gvals=(gvals,)
                m,lo,hi=bootstrap_mean(g.effect)
                r={'stress_id':stress,'reference':'baseline','metric':metric,'scope':scope,'n_paired_units':len(g),'mean_effect':m,'ci_low':lo,'ci_high':hi}
                r.update(dict(zip(group_cols,gvals)));rows.append(r)
trans_sum=pd.DataFrame(rows)
trans_sum.to_csv(RES/'transfer_parameter_sensitivity_summary_v20.csv',index=False)

abs_rows=[]
for group,g in trans.groupby(['stress_id','scale','regime']):
    r=dict(zip(['stress_id','scale','regime'],group));r['n']=len(g)
    for m in METRICS:r[m]=g[m].mean()
    abs_rows.append(r)
pd.DataFrame(abs_rows).to_csv(RES/'transfer_parameter_absolute_means_v20.csv',index=False)
print({'clearance_rows':len(clear),'clearance_summary':len(clear_sum),'transfer_rows':len(trans),'transfer_summary':len(trans_sum)})
