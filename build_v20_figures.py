from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results' / 'v20_stage1'
FIG = ROOT / 'figures' / 'v20_stage1'
FIG.mkdir(parents=True, exist_ok=True)
for p in FIG.glob('*'):
    if p.is_file():
        p.unlink()

ENDPOINT_LABELS = {
    'cost_per_completed_work_unit': 'Cost per completed work unit',
    'completion_fraction': 'Completion fraction',
    'horizon_censored_all_order_tardiness': 'Horizon-censored all-order tardiness',
    'on_time_fulfillment_fraction': 'On-time fulfillment fraction',
}
FAMILY_LABELS = {
    'myopic': 'Myopic',
    'reliability_slack': 'Reliability/slack',
    'bounded_assignment_search': 'Bounded assignment search',
}
COMPARISON_ORDER = [
    'A_static_matched_vs_online',
    'B_online_vs_failure',
    'C_failure_vs_proactive',
    'E1_proactive_vs_overflow',
    'E2_proactive_vs_transfer',
    'E3_proactive_vs_combined',
]
COMPARISON_LABELS = {
    'A_static_matched_vs_online': 'Frozen provider measurements → current measurements',
    'B_online_vs_failure': 'Online → failure-triggered',
    'C_failure_vs_proactive': 'Failure-triggered → proactive',
    'E1_proactive_vs_overflow': 'Proactive → overflow-only',
    'E2_proactive_vs_transfer': 'Proactive → transfer-only',
    'E3_proactive_vs_combined': 'Proactive → combined elastic',
}

def save(fig, stem):
    fig.savefig(FIG / f'{stem}.png', dpi=240, bbox_inches='tight')
    fig.savefig(FIG / f'{stem}.pdf', bbox_inches='tight')
    plt.close(fig)

# Figure 1: four-panel matched capability forest plots.
inf = pd.read_csv(RES / 'confirmatory_matched_inference_v20.csv')
for ep in ENDPOINT_LABELS:
    z = inf[inf.endpoint == ep].copy()
    z['comparison'] = pd.Categorical(z['comparison'], COMPARISON_ORDER, ordered=True)
    z['family_order'] = z.family.map({'myopic': 0, 'reliability_slack': 1, 'bounded_assignment_search': 2})
    z = z.sort_values(['comparison', 'family_order']).reset_index(drop=True)
    labels = [f"{COMPARISON_LABELS[c]} | {FAMILY_LABELS[f]}" for c, f in zip(z.comparison.astype(str), z.family)]
    y = np.arange(len(z))
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    ax.errorbar(z.effect, y, xerr=[z.effect-z.ci_low, z.ci_high-z.effect], fmt='o', capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel('Paired effect: capability B − capability A')
    ax.set_title(ENDPOINT_LABELS[ep])
    for i, row in z.iterrows():
        marker = '*' if row.holm_p < 0.05 else 'ns'
        ax.text(row.ci_high, i, f'  {marker}', va='center', fontsize=8)
    fig.tight_layout()
    save(fig, f'Figure_V20_1_matched_{ep}')

# Figure 2: backup mechanism decomposition.
bg = pd.read_csv(RES / 'backup_mechanism_decomposition_v20.csv')
cap_order = ['backup_overflow', 'backup_transfer', 'backup_combined']
fam_order = ['myopic', 'reliability_slack', 'bounded_assignment_search']
bg['capability'] = pd.Categorical(bg.capability, cap_order, ordered=True)
bg['family'] = pd.Categorical(bg.family, fam_order, ordered=True)
bg = bg.sort_values(['family', 'capability'])
labels = [f"{FAMILY_LABELS[str(f)]} | {str(c).replace('backup_', '').replace('_', ' ')}" for f,c in zip(bg.family,bg.capability)]
y = np.arange(len(bg))
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(y, bg.initial_use_share, label='Initial/overflow use')
ax.barh(y, bg.transfer_use_share, left=bg.initial_use_share, label='Transferred/recovery use')
ax.set_yticks(y, labels)
ax.set_xlim(0,1)
ax.set_xlabel('Share of backup activations')
ax.set_title('Elastic-capacity mechanism decomposition')
ax.legend(loc='lower right')
ax.invert_yaxis()
fig.tight_layout()
save(fig, 'Figure_V20_2_backup_mechanism_decomposition')

# Figure 3: cell-level heatmaps for online→failure, completion and tardiness.
cell = pd.read_csv(RES / 'cell_level_effects_v20.csv')
scales = ['small','medium','large']
regimes = ['normal','demand_shock','disruption','compound']
for ep in ['completion_fraction','horizon_censored_all_order_tardiness']:
    for fam in fam_order:
        z = cell[(cell.comparison=='B_online_vs_failure') & (cell.endpoint==ep) & (cell.family==fam)]
        mat = z.pivot(index='scale', columns='regime', values='effect_B_minus_A').reindex(index=scales, columns=regimes)
        fig, ax = plt.subplots(figsize=(7.2,4.3))
        im = ax.imshow(mat.to_numpy(), aspect='auto')
        ax.set_xticks(range(len(regimes)), [x.replace('_',' ') for x in regimes], rotation=25, ha='right')
        ax.set_yticks(range(len(scales)), scales)
        ax.set_title(f"Online → failure-triggered: {ENDPOINT_LABELS[ep]} | {FAMILY_LABELS[fam]}")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat.iloc[i,j]:.3f}', ha='center', va='center', fontsize=8)
        fig.colorbar(im, ax=ax, label='Paired effect')
        fig.tight_layout()
        save(fig, f'Figure_V20_3_cell_{ep}_{fam}')

# Figure 4: absolute cost-completion frontier for matched capabilities.
means = pd.read_csv(RES / 'matched_absolute_means_v20.csv')
fig, ax = plt.subplots(figsize=(9,7))
for fam in fam_order:
    g = means[means.family==fam]
    ax.scatter(g.cost_per_completed_work_unit, g.completion_fraction, label=FAMILY_LABELS[fam])
    for _, r in g.iterrows():
        short = str(r.capability).replace('_recomposition','').replace('backup_','').replace('_assignment','').replace('_',' ')
        ax.annotate(short, (r.cost_per_completed_work_unit, r.completion_fraction), fontsize=7, xytext=(3,3), textcoords='offset points')
ax.set_xlabel('Cost per completed work unit')
ax.set_ylabel('Completion fraction')
ax.set_title('Matched-capability cost–completion frontier')
ax.legend()
fig.tight_layout()
save(fig, 'Figure_V20_4_cost_completion_frontier')

# Figure 5: selection direction stability.
st = pd.read_csv(RES / 'selection_stability_summary_v20.csv')
st = st.set_index('comparison').reindex(COMPARISON_ORDER).reset_index()
fig, ax = plt.subplots(figsize=(9,5.2))
ax.barh(np.arange(len(st)), 100*st['mean'])
ax.set_yticks(np.arange(len(st)), [COMPARISON_LABELS[x] for x in st.comparison])
ax.set_xlim(0,100)
ax.set_xlabel('Direction stable across top-two anchors (%)')
ax.set_title('Anchor-selection sensitivity')
ax.invert_yaxis()
for i,v in enumerate(100*st['mean']): ax.text(v, i, f' {v:.1f}%', va='center')
fig.tight_layout()
save(fig, 'Figure_V20_5_selection_direction_stability')

# Figure 6: pooled single-process latency p95.
lat = pd.read_csv(RES / 'decision_latency_pooled_calls_v20.csv')
lat['family_order'] = lat.family.map({k:i for i,k in enumerate(fam_order)})
cap_order_full = ['static_matched','online_assignment','failure_recomposition','proactive_recomposition','backup_overflow','backup_transfer','backup_combined']
lat['cap_order'] = lat.capability.map({k:i for i,k in enumerate(cap_order_full)})
lat = lat.sort_values(['family_order','cap_order'])
labels = [f"{FAMILY_LABELS[f]} | {c.replace('_',' ')}" for f,c in zip(lat.family,lat.capability)]
fig, ax = plt.subplots(figsize=(10,8))
ax.barh(np.arange(len(lat)), lat.p95_ms)
ax.set_yticks(np.arange(len(lat)), labels)
ax.set_xlabel('Pooled single-process p95 decision latency (ms)')
ax.set_title('Runtime controller latency')
ax.invert_yaxis()
fig.tight_layout()
save(fig, 'Figure_V20_6_pooled_latency')

# Figure 7: information policy-library sensitivity.
info = pd.read_csv(RES / 'information_inference_v20.csv')
for ep in ENDPOINT_LABELS:
    z=info[info.endpoint==ep].copy().reset_index(drop=True)
    labels=[x.replace('_',' ') for x in z.boundary]
    y=np.arange(len(z))
    fig,ax=plt.subplots(figsize=(8,4.8))
    ax.errorbar(z.effect,y,xerr=[z.effect-z.ci_low,z.ci_high-z.effect],fmt='o',capsize=3)
    ax.axvline(0,linewidth=1)
    ax.set_yticks(y,labels)
    ax.set_xlabel('Boundary − current observation')
    ax.set_title(f'Policy-library information sensitivity: {ENDPOINT_LABELS[ep]}')
    fig.tight_layout()
    save(fig, f'Figure_V20_7_information_{ep}')

print(f'Created {len(list(FIG.glob("*.png")))} PNG and {len(list(FIG.glob("*.pdf")))} PDF figures.')
