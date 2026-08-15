from pathlib import Path
import copy,csv,json,multiprocessing as mp,sys,time,traceback,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from cmfg_core_v20.pomdp_env import POMDPCMFGEnv
from cmfg_core_v20.recomposition_architectures import NestedRecompositionPolicy
from cmfg_core_v20.controllers_v20 import V20ControllerPolicy
CFG=json.loads((ROOT/'code/cmfg_core_v20/config_v20.json').read_text())
SCALES=['small','medium','large'];REGIMES=['normal','demand_shock','disruption','compound']

def physical_seed(scale,regime,master_seed):
    return 20_000_000+100_000*SCALES.index(scale)+1_000*REGIMES.index(regime)+int(master_seed)

def setpath(c,path,v):
    node=c;parts=path.split('.')
    for k in parts[:-1]:node=node[k]
    node[parts[-1]]=v

def cfg_for(task):
    c=copy.deepcopy(CFG)
    for k,v in task.get('overrides',{}).items():
        if k=='__cap__':
            for x in c['provider_templates']:x['capacity']*=float(v)
        elif k=='__rel__':
            for x in c['provider_templates']:x['base_reliability']=min(.999,max(.85,x['base_reliability']+float(v)))
        elif k=='__rec__':
            for a,b in [('recovery_low','recovery_high'),('scheduled_recovery_low','scheduled_recovery_high')]:
                c['latent_dynamics'][a]=max(1,round(c['latent_dynamics'][a]*float(v)));c['latent_dynamics'][b]=max(c['latent_dynamics'][a],round(c['latent_dynamics'][b]*float(v)))
        else:setpath(c,k,v)
    return c

def build_policy(task):
    if task['kind']=='static':return NestedRecompositionPolicy('static_precommitment',task.get('boundary','current_observation'))
    if task['kind']=='controller':return V20ControllerPolicy(task['family'],task['capability'],task.get('boundary','current_observation'),task.get('params',{}))
    raise ValueError(task['kind'])

def signature(task):
    return hashlib.sha256(json.dumps(task,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def work(task):
    try:
        c=cfg_for(task);policy=build_policy(task)
        env=POMDPCMFGEnv(c,scenario=task['regime'],scale=task['scale'],seed=physical_seed(task['scale'],task['regime'],task['seed']),observability='base',model_mismatch=float(c['decision_process']['model_mismatch']),decisions_per_epoch=int(c['decision_process']['decisions_per_epoch']),review_trigger_mode=task.get('review_trigger_mode','shared_periodic'),static_plan=task.get('static_plan'),backup_assignment_mode=task.get('backup_mode','disabled'))
        obs=env.observe();lat=[]
        while not env.done:
            mask=env.action_mask(obs);st=time.perf_counter_ns();a=policy.choose(env,obs,mask);lat.append((time.perf_counter_ns()-st)/1e6);obs,_,_,_=env.step(a)
        import numpy as np
        row=env.summary();row.update({k:v for k,v in task.items() if k not in ['params','static_plan','overrides']})
        row['params_json']=json.dumps(task.get('params',{}),sort_keys=True,separators=(',',':'));row['static_plan_json']=json.dumps(task.get('static_plan',{}),sort_keys=True,separators=(',',':'));row['overrides_json']=json.dumps(task.get('overrides',{}),sort_keys=True,separators=(',',':'))
        arr=np.asarray(lat,float);row.update(latency_mean_ms=float(arr.mean()) if len(arr) else 0.0,latency_median_ms=float(np.median(arr)) if len(arr) else 0.0,latency_p95_ms=float(np.quantile(arr,.95)) if len(arr) else 0.0,latency_p99_ms=float(np.quantile(arr,.99)) if len(arr) else 0.0,latency_max_ms=float(arr.max()) if len(arr) else 0.0,latency_under_1ms_fraction=float(np.mean(arr<=1)) if len(arr) else 1.0,latency_under_5ms_fraction=float(np.mean(arr<=5)) if len(arr) else 1.0,latency_under_10ms_fraction=float(np.mean(arr<=10)) if len(arr) else 1.0,latency_under_50ms_fraction=float(np.mean(arr<=50)) if len(arr) else 1.0,policy_calls=len(arr))
        if task.get('exp') == 'LATENCY_SINGLE_PROCESS':
            row['latency_values_json'] = json.dumps([round(float(x), 9) for x in arr.tolist()], separators=(',', ':'))
        row['task_signature_sha256']=signature(task);row['evidence_origin']='fresh_v20_regeneration';row['status']='PASS';return row
    except Exception as exc:
        return {**{k:v for k,v in task.items() if k not in ['params','static_plan','overrides']},'status':'FAIL','error':repr(exc),'traceback':traceback.format_exc(),'task_signature_sha256':signature(task)}

def run(taskfile,out,workers=5,start=0,end=None):
    tasks=[json.loads(x) for x in Path(taskfile).read_text().splitlines() if x.strip()][start:end]
    ctx=mp.get_context('fork')
    with ctx.Pool(workers) as pool:rows=list(pool.imap_unordered(work,tasks,chunksize=2))
    fail=[r for r in rows if r.get('status')!='PASS']
    if fail:raise RuntimeError(fail[:2])
    rows=sorted(rows,key=lambda r:(str(r.get('exp','')),str(r.get('family','')),str(r.get('capability','')),str(r.get('method','')),str(r.get('scale','')),str(r.get('regime','')),int(r.get('seed',0))))
    fields=list(dict.fromkeys(k for r in rows for k in r));Path(out).parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(json.dumps({'tasks':len(tasks),'out':str(out),'workers':workers}))

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('taskfile');a.add_argument('out');a.add_argument('--workers',type=int,default=5);a.add_argument('--start',type=int,default=0);a.add_argument('--end',type=int);z=a.parse_args();run(z.taskfile,z.out,z.workers,z.start,z.end)
