"""Bounded T-only validation run; never automatically expands the task."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import argparse
import hashlib
import json
import time
from pathlib import Path
from .train import atomic_json, append_json
from .dense_t import TERMS


def curves(out):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(s) for s in (out/'metrics.jsonl').read_text().splitlines()]
    ev = [json.loads(s) for s in (out/'evaluations.jsonl').read_text().splitlines()] if (out/'evaluations.jsonl').exists() else []
    plt.rcParams.update({'figure.facecolor':'#f1f4ef', 'axes.facecolor':'#f1f4ef',
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    x = [r['step']/1e6 for r in rows]
    axs[0,0].plot(x, [r['mean_episode_return'] for r in rows], color='#e7783e')
    axs[0,0].set_title('Episode return · latest 1,000 completed episodes')
    for term in TERMS:
        axs[0,1].plot(x, [r['reward/'+term] for r in rows], label=term)
    axs[0,1].set_title('Reward components · mean per transition in rollout')
    axs[0,1].legend()
    axs[1,0].plot(x, [100*r['train_success'] if r['train_success'] is not None else None for r in rows], label='Training · rolling 1,000')
    for split in ('monitor', 'confirmation', 'final'):
        data = [r for r in ev if r['split'] == split]
        if data:
            axs[1,0].plot([r['step']/1e6 for r in data], [100*r['success_rate'] for r in data], 'o-', label=split)
    axs[1,0].set_ylim(-1, 101)
    axs[1,0].set_title('Success (%) · fixed T, ±15 degrees')
    axs[1,0].legend()
    axs[1,1].plot(x, [r['mean_coverage'] for r in rows], label='Coverage')
    axs[1,1].plot(x, [r['mean_center_distance_px']/156 for r in rows], label='Center distance / 156')
    axs[1,1].plot(x, [r['mean_contact_gap_px']/156 for r in rows], label='Contact gap / 156')
    axs[1,1].set_title('State diagnostics · rollout means')
    axs[1,1].legend()
    for ax in axs.flat:
        ax.set_xlabel('Environment transitions (millions)')
        ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        tmp = out/f'.curves.tmp.{suffix}'
        fig.savefig(tmp, dpi=160)
        tmp.replace(out/f'curves.{suffix}')
    plt.close(fig)
    for name, data in [('reward_success_history', rows), ('evaluation_history', ev)]:
        if data:
            fields = sorted(set().union(*(r.keys() for r in data)))
            with (out/f'{name}.csv.tmp').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(data)
            (out/f'{name}.csv.tmp').replace(out/f'{name}.csv')
    atomic_json(out/'curve_service_status.json', dict(state='running', mode='integrated_per_rollout',
        step=rows[-1]['step'], updated_at=time.time(), reward_points=len(rows), evaluation_points=len(ev)))


def evaluate(model, args, out, step, split='monitor', cases=64, seed=314159):
    import numpy as np
    from .vec_env import GroupedVecEnv
    env = GroupedVecEnv(32, 8, variant='dense_t', font_path=args.font, max_episode_steps=args.episode_limit)
    records = []
    try:
        for start in range(0, cases, 32):
            env.seed(seed+start)
            obs = env.reset()
            reset = env.env_method('get_reset_record')
            finished = np.zeros(32, bool)
            while not finished.all():
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = env.step(actions)
                for i in np.flatnonzero(dones & ~finished):
                    v = infos[i]
                    records.append(dict(case_id=start+int(i), seed=seed+start+int(i),
                        success=bool(v['is_success']), coverage=v['coverage'], best_coverage=v['best_coverage'],
                        center_distance_px=v['center_distance_px'], contact_gap_px=v['contact_gap_px'],
                        initial_coverage=v['initial_coverage'], steps=v['steps'],
                        reward_terms=v['reward_term_sums'], **reset[i]))
                finished |= dones
    finally:
        env.close()
    result = dict(step=step, split=split, cases=len(records), seed=seed,
                  successes=sum(r['success'] for r in records),
                  mean_coverage=float(np.mean([r['coverage'] for r in records])))
    result['success_rate'] = result['successes']/len(records)
    atomic_json(out/f'evaluation_{split}_{step:010d}.json', dict(summary=result, episodes=records))
    append_json(out/'evaluations.jsonl', result)
    print('EVALUATION', json.dumps(result), flush=True)
    return result


def main():
    import fcntl
    import traceback
    from collections import deque
    import numpy as np
    import torch
    import stable_baselines3 as sb3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from .vec_env import GroupedVecEnv
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--font', required=True)
    parser.add_argument('--num-envs', type=int, default=200)
    parser.add_argument('--workers', type=int, default=50)
    parser.add_argument('--steps', type=int, default=5120000)
    parser.add_argument('--eval-every', type=int, default=256000)
    parser.add_argument('--episode-limit', type=int, default=600)
    parser.add_argument('--rollout', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=2560)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.num_envs*args.rollout % args.batch_size:
        parser.error('Batch size must divide rollout size')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'config.json').exists():
        raise RuntimeError('Refusing to overwrite an existing run')
    root = Path(__file__).resolve().parents[1]
    source = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
              for folder in ('rl', 'push_any_letter') for p in sorted((root/folder).glob('*.py'))}
    config = dict(vars(args), algorithm='PPO', reward_version='direct_dense_t_v1',
        reward=dict(center=-.02, contact=-.002, overlap_error=-.02, time=-.001, success=10., length_scale_px=156.),
        reset=dict(letter='T', goal=[320,320,0], angle_offset_degrees=15, position_disk_radius_px=80,
                   pusher_surface_gap_px=[4,16], reject_successful_reset=True, fixed_distribution=True),
        gamma=.999, gae_lambda=.95, learning_rate=.0003, n_epochs=4, ent_coef=.005,
        target_kl=.03, hidden=[256,256], observation='state72', action='relative_waypoint_60px',
        friction=1.4, damping=.12, success_coverage=.95, source_sha256=source,
        font_sha256=hashlib.sha256(Path(args.font).read_bytes()).hexdigest(),
        torch=torch.__version__, stable_baselines3=sb3.__version__,
        physical_gpu_mask=os.environ.get('CUDA_VISIBLE_DEVICES'),
        promotion_gate='Two consecutive fixed 64-case evals >=80%, then fresh 256-case confirmation >=80%. Stop for review; no auto-expansion.',
        source_parent_revision=os.environ.get('PUSH_LETTER_CODE_REVISION'), started_at=time.time())
    atomic_json(out/'config.json', config)
    # Exact tested source snapshot remains with the run even if deployment changes later.
    import shutil
    for rel in source:
        target = out/'source'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/rel, target)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.15, 0)
    started = time.monotonic()
    env = model = None
    qualified = False
    class Record(BaseCallback):
        def __init__(self):
            super().__init__()
            self.episodes = deque(maxlen=1000)
            self.last_eval = 0
            self.streak = 0
            self.sums = dict.fromkeys(TERMS, 0.)
            self.count = 0
            self.diag = np.zeros(3)
        def _on_step(self):
            for info in self.locals['infos']:
                for k in TERMS:
                    self.sums[k] += info['reward_terms'][k]
                self.diag += [info['coverage'], info['center_distance_px'], info['contact_gap_px']]
                self.count += 1
                if 'episode' in info:
                    episode = dict(step=int(self.num_timesteps), success=bool(info['is_success']),
                        reward=info['episode']['r'], length=info['episode']['l'],
                        coverage=info['coverage'], reward_terms=info['reward_term_sums'])
                    append_json(out/'episodes.jsonl', episode)
                    self.episodes.append(episode)
            return not qualified
        def _on_rollout_start(self):
            nonlocal qualified
            step = int(self.num_timesteps)
            if not self.count:
                return
            metrics = {k:float(v) for k,v in model.logger.name_to_value.items()
                       if k.startswith('train/') and isinstance(v, (int,float,np.number))}
            if not all(np.isfinite(v) for v in metrics.values()):
                raise FloatingPointError('Nonfinite training metrics')
            row = dict(step=step, elapsed_seconds=time.monotonic()-started,
                fps=step/max(1,time.monotonic()-started), episodes_window=len(self.episodes),
                mean_episode_return=float(np.mean([e['reward'] for e in self.episodes])) if self.episodes else None,
                train_success=float(np.mean([e['success'] for e in self.episodes])) if self.episodes else None,
                mean_coverage=float(self.diag[0]/self.count), mean_center_distance_px=float(self.diag[1]/self.count),
                mean_contact_gap_px=float(self.diag[2]/self.count),
                **{'reward/'+k:v/self.count for k,v in self.sums.items()}, **metrics)
            append_json(out/'metrics.jsonl', row)
            for k in TERMS:
                model.logger.record('reward/'+k, row['reward/'+k])
            if row['train_success'] is not None:
                model.logger.record('success/train_rolling_1000', row['train_success'])
            self.sums = dict.fromkeys(TERMS, 0.)
            self.diag[:] = 0
            self.count = 0
            model.save(out/'ppo_latest')
            if not args.smoke and step-self.last_eval >= args.eval_every:
                atomic_json(out/'status.json', dict(status='evaluating', step=step, pid=os.getpid()))
                model.save(out/f'ppo_{step:010d}')
                result = evaluate(model, args, out, step)
                self.last_eval = step
                self.streak = self.streak+1 if result['success_rate'] >= .8 else 0
                if self.streak >= 2:
                    confirm_seed = 271828 + 256*(step//args.eval_every)
                    confirm = evaluate(model, args, out, step, 'confirmation', 256, confirm_seed)
                    qualified = confirm['success_rate'] >= .8
                    if not qualified:
                        self.streak = 0
            curves(out)
            atomic_json(out/'status.json', dict(status='running', pid=os.getpid(), total_steps=args.steps,
                                               qualified=qualified, **row))
            print('UPDATE', json.dumps(row), flush=True)
        def _on_training_end(self):
            self._on_rollout_start()
    try:
        atomic_json(out/'status.json', dict(status='starting', pid=os.getpid()))
        env = GroupedVecEnv(args.num_envs, args.workers, variant='dense_t', font_path=args.font,
                            max_episode_steps=args.episode_limit)
        model = sb3.PPO('MlpPolicy', env, device=args.device, seed=args.seed, n_steps=args.rollout,
            batch_size=args.batch_size, n_epochs=4, learning_rate=3e-4, gamma=.999, gae_lambda=.95,
            ent_coef=.005, target_kl=.03, policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256])))
        model.set_logger(configure(str(out), ['csv', 'tensorboard']))
        if not args.smoke:
            atomic_json(out/'status.json', dict(status='baseline_evaluation', step=0, pid=os.getpid()))
            evaluate(model, args, out, 0)
        model.learn(total_timesteps=args.steps, callback=Record())
        model.save(out/'ppo_final')
        if not args.smoke and not qualified:
            evaluate(model, args, out, model.num_timesteps, 'final', 256, 271828)
        curves(out)
        atomic_json(out/'status.json', dict(status='complete', step=model.num_timesteps,
            qualified_for_expansion=qualified, expansion_started=False, elapsed_seconds=time.monotonic()-started))
        atomic_json(out/'curve_service_status.json', dict(state='complete', step=model.num_timesteps, updated_at=time.time()))
    except BaseException:
        atomic_json(out/'status.json', dict(status='failed', step=model.num_timesteps if model else 0,
                                           traceback=traceback.format_exc()))
        raise
    finally:
        if env is not None:
            env.close()
        lock.close()


if __name__ == '__main__':
    main()
