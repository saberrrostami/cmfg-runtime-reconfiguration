"""Replay dispatch with the eligibility rule and the assignment limit."""
import argparse,csv,json,math,time,collections,multiprocessing as mp
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "observation_and_seed_analyses"))
import run_revision as rr

KEY=('scale','regime','family','seed','archived_capability','budget','interval','information')
AUDIT=('initial','failure','proactive','proactive_keep','proactive_switch','full_epochs','ledger_verified_steps','ledger_nonzero_steps')

def gated_class(base):
    class Gate(base):
        def _permitted(self,op,p):
            physical=p.available and (op.assigned_provider is None or p.id==op.assigned_provider or (op.interruptible and op.cooldown<=0 and op.migrations<self.config['reconfiguration']['max_migrations']))
            if not physical:return False
            return op.assigned_provider==p.id or getattr(self,'_last_assignment_epoch',{}).get(p.id)!=self.time
        def action_mask(self,observation=None):
            mask=super().action_mask(observation)
            op=self._focal_operation()
            if op is not None:
                for i,p in enumerate(self._provider_candidates(op.service_type)):
                    mask[i]=mask[i] and self._permitted(op,p)
                assert any(mask[:4])
            return mask
        def _assign_provider(self,op,provider):
            if op.assigned_provider!=provider.id:
                if not hasattr(self,'_last_assignment_epoch'):self._last_assignment_epoch={}
                assert self._last_assignment_epoch.get(provider.id)!=self.time
                self._last_assignment_epoch[provider.id]=self.time
            return super()._assign_provider(op,provider)
        def _eligible(self,op):
            if op.next_decision_time>self.time:return False
            return any(self._permitted(op,p) for p in self._provider_candidates(op.service_type))
        def _focal_operation(self):
            return next((op for op in self.ready if self._eligible(op)),None)
        def _pop_focal_operation(self):
            for i,op in enumerate(self.ready):
                if self._eligible(op):return self.ready.pop(i)
            return None
    return Gate
def simulation(job):
    orig,budget,information=job; eng=rr.engine
    task={**orig,'overrides':{**orig.get('overrides',{}),'decision_process.decisions_per_epoch':budget,'reconfiguration.review_interval':3}}
    c=eng.cfg_for(task);policy=eng.build_policy(task)
    env=gated_class(eng.POMDPCMFGEnv)(c,scenario=task['regime'],scale=task['scale'],seed=eng.physical_seed(task['scale'],task['regime'],task['seed']),observability='base',model_mismatch=float(c['decision_process']['model_mismatch']),decisions_per_epoch=budget,review_trigger_mode=task['review_trigger_mode'],static_plan=task.get('static_plan'),backup_assignment_mode=task.get('backup_mode','disabled'))
    obs=env.observe();ledger=collections.defaultdict(float);audit=collections.Counter();last_epoch=-1
    while not env.done:
        epoch=env.time
        if epoch!=last_epoch: ledger.clear();last_epoch=epoch
        mask=env.action_mask(obs);focal=obs['current_operation'];view=obs
        if information=='ledger' and ledger:
            view={**obs,'providers':[dict(r,workload=max(0.,float(r['workload'])+ledger.get(int(r['provider_id']),0.))) for r in obs['providers']]}
        action=policy.choose(env,view,mask)
        reason=focal['review_reason'] if focal else None
        if focal:
            audit[reason]+=1
            if env.decision_slots_used+1==budget:audit['full_epochs']+=1
        # Progress since assignment is already used by the frozen scorer. No new health/failure sensing.
        changes={}
        if information=='ledger' and focal is not None and 0<=action<4:
            dest=env._provider_candidates(focal['service_type'])[action].id
            src=focal['assigned_provider']; previous=focal['previous_provider']; rem=float(focal['remaining'])
            if src!=dest:
                if src is not None:changes[int(src)]=-rem
                target=src if src is not None else previous
                extra=0.0 if target is None or target==dest else c['reconfiguration']['migration_setup_work']+c['reconfiguration']['migration_partial_loss_fraction']*max(0.,float(env._focal_operation().processed_since_assignment))
                changes[dest]=rem+extra
        # True queue work is checked only after action; never supplied to policy.
        before=[p.workload for p in env.providers] if information=='ledger' else None
        obs,_,_,info=env.step(action)
        if reason=='proactive':audit['proactive_keep' if info['event']=='keep' else 'proactive_switch']+=1
        if information=='ledger' and not info['physical_epoch_advanced']:
            assert all(math.isclose(p.workload-before[p.id],changes.get(p.id,0.),rel_tol=1e-8,abs_tol=1e-8) for p in env.providers),(epoch,info,changes)
            for k,v in changes.items():ledger[k]+=v
            audit['ledger_verified_steps']+=1;audit['ledger_nonzero_steps']+=bool(changes)
    s=env.summary();assert s['deferrals']==0;assert audit['initial']+audit['failure']+audit['proactive']==s['decision_count'];assert audit['proactive_keep']==s['keep_actions'];assert audit['proactive_switch']==s['proactive_provider_switches']
    return {**{k:task[k] for k in rr.TASK_KEY},'archived_capability':task['capability'],'budget':budget,'interval':3,'information':information,'source_task_signature_sha256':eng.signature(orig),**{k:s[k] for k in rr.CHECK},**{k:audit[k] for k in AUDIT},'epochs':env.horizon,'source':'fresh'}
def key(r):return tuple(str(r[k]) for k in KEY)
def main():
    p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('s41',type=Path);p.add_argument('output',type=Path);p.add_argument('--seeds',type=int,default=30);p.add_argument('--workers',type=int,default=4);a=p.parse_args();root=a.frozen.resolve();rr.initialize(root)
    ts=[json.loads(l) for l in (root/'tasks_v20/CORE_MATCHED.jsonl').read_text().splitlines()];ts=[t for t in ts if t['scale'] in ('small','large') and t['regime'] in ('demand_shock','compound') and t['capability'] in ('failure_recomposition','proactive_recomposition')];seeds=sorted({t['seed'] for t in ts})[:a.seeds];ts=[t for t in ts if t['seed'] in seeds];assert len(ts)==24*len(seeds)
    prior={(r['capability'],rr.key(r)):r for r in rr.data_rows(root/'data/v20_stage1/CORE_MATCHED.csv')}
    old={(r['archived_capability'],rr.key(r),int(r['budget'])):r for r in rr.data_rows(a.s41) if int(r['interval'])==3}
    done=set();start=time.monotonic()
    if a.output.exists() and a.output.stat().st_size:done={key(r) for r in rr.data_rows(a.output)}
    jobs=[];reuse=[]
    for t in ts:
        for b in (3,6,9):
            for mode in ('paced',):
                base={**{k:t[k] for k in rr.TASK_KEY},'archived_capability':t['capability'],'budget':b,'interval':3,'information':mode,'source_task_signature_sha256':rr.engine.signature(t)}
                if key(base) in done:continue
                prev=old.get((t['capability'],rr.key(t),b)) if mode=='frozen' else None
                if prev:
                    assert prev['source_task_signature_sha256']==base['source_task_signature_sha256']
                    reuse.append({**base,**{k:prev[k] for k in rr.CHECK},**{k:prev[k] for k in AUDIT if not k.startswith('ledger_')},'ledger_verified_steps':0,'ledger_nonzero_steps':0,'epochs':prev['epochs'],'source':'S41'})
                else:jobs.append((t,b,mode))
    jobs.sort(key=lambda j:(j[0]['seed'],j[0]['scale'],j[0]['regime'],j[0]['family'],j[0]['capability'],j[1],j[2]))
    print('seeds',seeds,'reuse',len(reuse),'new',len(jobs),'already',len(done),flush=True)
    with a.output.open('a',newline='') as f:
        w=None
        def write(r):
            nonlocal w
            orig=prior[(r['archived_capability'],rr.key(r))];assert r['source_task_signature_sha256']==orig['task_signature_sha256'];assert int(r['arrived_orders'])==int(orig['arrived_orders'])
            if r['information']=='frozen' and int(r['budget'])==3:
                for k in rr.CHECK:assert math.isclose(float(r[k]),float(orig[k]),rel_tol=1e-10,abs_tol=1e-11),(k,r[k],orig[k])
            if w is None:
                w=csv.DictWriter(f,fieldnames=r.keys());
                if not done:w.writeheader()
            assert key(r) not in done;done.add(key(r));w.writerow(r);f.flush()
        for r in reuse:write(r)
        with mp.get_context('fork').Pool(a.workers,rr.initialize,(root,)) as pool:
            for j,r in enumerate(pool.imap(simulation,jobs,chunksize=1),1):
                write(r)
                if j%48==0 or j==len(jobs):print(f'{j}/{len(jobs)} new; {time.monotonic()-start:.1f}s',flush=True)
if __name__=='__main__':main()
