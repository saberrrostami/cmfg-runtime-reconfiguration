from pathlib import Path
import sys,pandas as pd
from analyze_v20_stage1 import paired,holm,PRIMARY,FAMILIES,CONTRASTS
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data/v20_stage1';out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
core=pd.read_csv(DATA/'CORE_MATCHED.csv');info=pd.read_csv(DATA/'I_TEST.csv')
rows=[]
for cname,A,B in CONTRASTS:
 famrows=[]
 for fam in FAMILIES:
  a=core[(core.family==fam)&(core.capability==A)];b=core[(core.family==fam)&(core.capability==B)]
  for ep in PRIMARY:
   r=paired(a,b,ep,f'{cname}|{fam}|{ep}');r.update(family=fam,comparison=cname,policy_A=A,policy_B=B,endpoint=ep,difference='B_minus_A',estimand='matched permission/information-state capability contrast with fixed controller anchor');famrows.append(r)
 q=holm([r['raw_p'] for r in famrows])
 for r,x in zip(famrows,q):r['holm_p']=float(x);r['confirmatory']=True;rows.append(r)
pd.DataFrame(rows).to_csv(out/'confirmatory_matched_inference_v20.csv',index=False)
ir=[];base=info[info.boundary=='current_observation']
for b in sorted(set(info.boundary)-{'current_observation'}):
 for ep in PRIMARY:
  r=paired(base,info[info.boundary==b],ep,f'info|{b}|{ep}',B=8000,R=30000);r.update(boundary=b,reference='current_observation',endpoint=ep,interpretation_scope='best observed performance within the evaluated four-candidate policy library; secondary and policy-class dependent');ir.append(r)
q=holm([r['raw_p'] for r in ir])
for r,x in zip(ir,q):r['holm_p']=float(x)
pd.DataFrame(ir).to_csv(out/'information_inference_v20.csv',index=False)
