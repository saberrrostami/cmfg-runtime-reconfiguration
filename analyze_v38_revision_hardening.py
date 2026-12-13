from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import skew, ttest_1samp, bootstrap

ROOT = Path(__file__).resolve().parent
CORE = ROOT / 'data' / 'v20_stage1' / 'CORE_MATCHED.csv'
CONF = ROOT / 'results' / 'v20_stage1' / 'confirmatory_matched_inference_v20.csv'
OUT = ROOT / 'results' / 'v20_stage1'

ENDPOINTS = [
    'cost_per_completed_work_unit',
    'completion_fraction',
    'horizon_censored_all_order_tardiness',
    'on_time_fulfillment_fraction',
]

def seed_for(*parts):
    s='|'.join(map(str,parts)).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], 'big') % (2**32)

def holm(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); adj=np.empty(m); running=0.0
    for rank, idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]); adj[idx]=min(1.0,running)
    return adj

def bca_mean(x, tag):
    x=np.asarray(x,float)
    if np.allclose(x,x[0],rtol=0,atol=1e-14):
        return float(x.mean()), float(x.mean()), 'deterministic'
    rng=np.random.default_rng(seed_for('v38',tag))
    r=bootstrap((x,), np.mean, confidence_level=.95, n_resamples=50000, method='BCa', random_state=rng)
    return float(r.confidence_interval.low), float(r.confidence_interval.high), 'BCa'

def pooled_seed_diff(core,fam,a,b,ep):
    sub=core[(core.family==fam)&(core.capability.isin([a,b]))]
    m=sub.groupby(['capability','seed'])[ep].mean().unstack('capability')
    return (m[b]-m[a]).sort_index()

def cell_seed_diff(core,a,b,scale,scenario,ep):
    sub=core[(core.scale==scale)&(core.scenario==scenario)&(core.capability.isin([a,b]))]
    m=sub.groupby(['capability','seed'])[ep].mean().unstack('capability')
    return (m[b]-m[a]).sort_index()

def main():
    core=pd.read_csv(CORE)
    conf=pd.read_csv(CONF)
    fams=['myopic','reliability_slack','bounded_assignment_search']

    # S28: robustness of prespecified confirmatory inference
    rows=[]
    pairs=conf[['comparison','policy_A','policy_B']].drop_duplicates().to_dict('records')
    for pr in pairs:
        block=[]
        for fam in fams:
            for ep in ENDPOINTS:
                d=pooled_seed_diff(core,fam,pr['policy_A'],pr['policy_B'],ep).values
                tt=ttest_1samp(d,0.0)
                orig=conf[(conf.comparison==pr['comparison'])&(conf.family==fam)&(conf.endpoint==ep)].iloc[0]
                block.append({
                    'comparison':pr['comparison'],'policy_A':pr['policy_A'],'policy_B':pr['policy_B'],
                    'family':fam,'endpoint':ep,'n':len(d),'mean_effect':d.mean(),
                    'paired_difference_skewness':skew(d,bias=False),
                    'zero_difference_count':int(np.sum(np.isclose(d,0.0,rtol=0,atol=1e-12))),
                    'prespecified_signflip_raw_p':orig.raw_p,'prespecified_signflip_holm_p':orig.holm_p,
                    'paired_t_statistic':tt.statistic,'paired_t_raw_p':tt.pvalue,
                })
        h=holm([r['paired_t_raw_p'] for r in block])
        for r,a in zip(block,h):
            r['paired_t_holm_p']=a
            r['holm_significance_concordant']=bool((r['prespecified_signflip_holm_p']<.05)==(a<.05))
        rows.extend(block)
    robust=pd.DataFrame(rows)
    robust.to_csv(OUT/'inferential_robustness_v38.csv',index=False)

    # S29: direct backup-mode contrasts, secondary/exploratory
    direct_pairs=[
        ('Transfer-only - Overflow-only','backup_overflow','backup_transfer'),
        ('Combined - Transfer-only','backup_transfer','backup_combined'),
        ('Combined - Overflow-only','backup_overflow','backup_combined'),
    ]
    rows=[]
    for label,a,b in direct_pairs:
        for fam in fams:
            for ep in ENDPOINTS:
                d=pooled_seed_diff(core,fam,a,b,ep).values
                lo,hi,method=bca_mean(d,('backup',label,fam,ep))
                rows.append({'comparison':label,'policy_A':a,'policy_B':b,'family':fam,'endpoint':ep,
                             'n':len(d),'effect':d.mean(),'ci_low':lo,'ci_high':hi,'ci_method':method})
    pd.DataFrame(rows).to_csv(OUT/'backup_mode_direct_contrasts_v38.csv',index=False)

    # S30: uncertainty for the eight cells selected in main Table 3
    cells=[
        ('Online - Failure-triggered','online_assignment','failure_recomposition','small','demand_shock'),
        ('Online - Failure-triggered','online_assignment','failure_recomposition','small','compound'),
        ('Online - Failure-triggered','online_assignment','failure_recomposition','large','demand_shock'),
        ('Online - Failure-triggered','online_assignment','failure_recomposition','large','compound'),
        ('Proactive - Transfer-only','proactive_recomposition','backup_transfer','small','demand_shock'),
        ('Proactive - Transfer-only','proactive_recomposition','backup_transfer','small','compound'),
        ('Proactive - Transfer-only','proactive_recomposition','backup_transfer','large','demand_shock'),
        ('Proactive - Transfer-only','proactive_recomposition','backup_transfer','large','compound'),
    ]
    rows=[]
    for label,a,b,scale,scenario in cells:
        for ep in ['completion_fraction','horizon_censored_all_order_tardiness']:
            d=cell_seed_diff(core,a,b,scale,scenario,ep).values
            lo,hi,method=bca_mean(d,('heterogeneity',label,scale,scenario,ep))
            rows.append({'comparison':label,'policy_A':a,'policy_B':b,'scale':scale,'scenario':scenario,
                         'endpoint':ep,'n':len(d),'effect':d.mean(),'ci_low':lo,'ci_high':hi,'ci_method':method})
    pd.DataFrame(rows).to_csv(OUT/'selected_heterogeneity_uncertainty_v38.csv',index=False)

    summary={
      'confirmatory_rows':len(robust),
      'holm_significance_concordant_rows':int(robust.holm_significance_concordant.sum()),
      'direct_backup_rows':36,
      'selected_heterogeneity_rows':16,
      'simulation_reruns_performed':False,
    }
    (OUT/'revision_hardening_summary_v38.json').write_text(pd.Series(summary).to_json(indent=2),encoding='utf-8')
    print(summary)

if __name__=='__main__': main()
