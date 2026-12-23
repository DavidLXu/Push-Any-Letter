import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['SDL_VIDEODRIVER']='dummy'
import argparse,json,time,hashlib,fcntl
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from .vec_env import GroupedVecEnv
from .train import atomic_json,append_json

KEYS=['coverage','best_coverage','coverage_gain','reversal_rate','contact_rate','low_motion_rate','object_displacement']

def evaluate(model,out,step,repeat,easy=False,difficulty=0.,batches=1,seed=314159,scope='monitor'):
    env=GroupedVecEnv(52,13,font_path='Arial-Bold.ttf',action_repeat=repeat,easy=easy)
    env.env_method('set_difficulty',difficulty)
    records=[]
    try:
        for batch in range(batches):
            env.seed(seed+52*batch);env.set_options([dict(letter='T',full=not easy)]*52)
            obs=env.reset();reset_records=env.env_method('get_reset_record');done=np.zeros(52,bool)
            while not done.all():
                action,_=model.predict(obs,deterministic=True)
                obs,_,ds,infos=env.step(action)
                for i in np.flatnonzero(ds & ~done):
                    x=infos[i];records.append(dict(case_id=batch*52+int(i),seed=seed+batch*52+int(i),success=bool(x['is_success']),steps=x['steps'],**{k:float(x[k]) for k in KEYS},**reset_records[i]))
                done |= ds
    finally:env.close()
    summary=dict(step=step,scope=scope,easy=easy,difficulty=difficulty,cases=len(records),success_rate=float(np.mean([r['success'] for r in records])),**{k:float(np.mean([r[k] for r in records])) for k in KEYS})
    atomic_json(out/f'{scope}_{step:010d}_{len(records)}.json',dict(summary=summary,episodes=records))
    append_json(out/'evaluations.jsonl',summary)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--repeat',type=int,default=1);p.add_argument('--easy',action='store_true');p.add_argument('--budget',type=int,default=6291456);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=Path('runs')/a.name;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'config.json').exists():raise RuntimeError('Refusing to overwrite existing run')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    envs,workers=(8,2) if a.smoke else (128,32)
    rollout=32 if a.smoke else 128//a.repeat
    batch=128 if a.smoke else 2048//a.repeat
    config=dict(vars(a),num_envs=envs,workers=workers,rollout=rollout,batch_size=batch,gamma=.99**a.repeat,gae_lambda=.95**a.repeat,seed=42,success_bonus=100,success_threshold=.95,reward_scale_px_per_metre=780,physics_friction=1.4,physical_budget=a.budget,steps_unit='20Hz simulator control steps; policy decisions tracked separately',font_sha256=hashlib.sha256(Path('Arial-Bold.ttf').read_bytes()).hexdigest(),source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for d in ['rl','push_any_letter'] for f in Path(d).glob('*.py')})
    atomic_json(out/'config.json',config)
    env=GroupedVecEnv(envs,workers,font_path='Arial-Bold.ttf',action_repeat=a.repeat,easy=a.easy)
    env.env_method('set_difficulty',0.0 if a.easy else 1.)
    m=PPO('MlpPolicy',env,device='cuda:0',seed=42,n_steps=rollout,batch_size=batch,n_epochs=4,learning_rate=3e-4,gamma=config['gamma'],gae_lambda=config['gae_lambda'],ent_coef=.005,clip_range=.2,target_kl=.03,policy_kwargs=dict(net_arch=dict(pi=[256,256],vf=[256,256])))
    m.set_logger(configure(str(out),['csv','tensorboard']))
    start=time.monotonic()
    class Monitor(BaseCallback):
        def __init__(self):
            super().__init__();self.physical=0;self.last_eval=0;self.history=[];self.reason=None;self.difficulty=0.;self.best=-1.;self.easy_history=[]
        def _on_step(self):
            self.physical+=sum(x['physical_steps'] for x in self.locals['infos'])
            if (out/'STOP').exists():self.reason='external_review_stop'
            if self.physical>=a.budget:self.reason=self.reason or 'budget_reached'
            return self.reason is None
        def _on_rollout_end(self):
            metrics={k:float(v) for k,v in m.logger.name_to_value.items() if k.startswith('train/') and isinstance(v,(float,int,np.number))}
            if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError('Non-finite training metrics')
            state=dict(status='running',physical_steps=self.physical,policy_decisions=m.num_timesteps,budget=a.budget,elapsed=time.monotonic()-start,difficulty=self.difficulty,**metrics)
            atomic_json(out/'status.json',state);append_json(out/'metrics.jsonl',state)
            m.save(out/'latest')
            if not a.smoke and self.physical-self.last_eval>=524288:
                r=evaluate(m,out,self.physical,a.repeat);self.history.append(r);self.last_eval=self.physical
                print('EVAL',json.dumps(r),flush=True)
                score=r['success_rate']+r['best_coverage']*.01
                if score>self.best:self.best=score;m.save(out/'best')
                if a.easy:
                    e=evaluate(m,out,self.physical,a.repeat,True,self.difficulty,seed=161803,scope='easy_monitor');self.easy_history.append(e)
                    if e['success_rate']>=.6 and self.difficulty<1:
                        self.difficulty=min(1.,self.difficulty+.15);env.env_method('set_difficulty',self.difficulty)
                        self.easy_history=[]
                    relevant=self.easy_history
                    baseline=easy_baseline
                else:relevant=self.history;baseline=full_baseline
                if self.physical>=2097152 and len(relevant)>=3:
                    recent=relevant[-3:]
                    no_success=all(x['success_rate']==0 for x in recent)
                    no_gain=max(x['best_coverage'] for x in recent)<=baseline['best_coverage']+.03
                    stuck=all(x['low_motion_rate']>.9 or (x['reversal_rate']>.8 and x['coverage_gain']<=.01) for x in recent)
                    if no_success and (no_gain or stuck):self.reason='no_success_and_no_progress_or_stuck_3_evals'
    cb=Monitor()
    try:
        atomic_json(out/'status.json',dict(status='baseline_evaluation'))
        full_baseline=evaluate(m,out,0,a.repeat) if not a.smoke else {}
        easy_baseline=evaluate(m,out,0,a.repeat,True,0.,seed=161803,scope='easy_monitor') if a.easy and not a.smoke else {}
        while cb.reason is None:
            # Reuse the model/optimizer, but schedule one bounded rollout block at a time.
            m.learn(total_timesteps=envs*rollout,reset_num_timesteps=False,callback=cb)
        m.save(out/'final')
        if not a.smoke:
            r=evaluate(m,out,cb.physical,a.repeat)
            score=r['success_rate']+.01*r['best_coverage']
            if score>cb.best:m.save(out/'best')
        atomic_json(out/'status.json',dict(status='complete',reason=cb.reason,physical_steps=cb.physical,policy_decisions=m.num_timesteps,elapsed=time.monotonic()-start,difficulty=cb.difficulty))
    except BaseException:
        import traceback
        atomic_json(out/'status.json',dict(status='failed',physical_steps=cb.physical,traceback=traceback.format_exc()));raise
    finally:env.close();lock.close()
if __name__=='__main__':main()
