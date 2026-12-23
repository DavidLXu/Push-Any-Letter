# Direct dense reward: T pilot

This bounded online PPO experiment tests the proposed reward before adding letters or broadening the start distribution. It starts from fresh weights, uses no demonstration dataset, and preserves the failed 52-letter run unchanged.

The goal is T at (320,320,0). Object positions are uniform in an 80-pixel disk around the goal; angular offsets are uniform in ±15 degrees. Already-successful starts are rejected. The pusher begins with 4–16 pixels of surface clearance on a randomly selected outer boundary direction. The episode limit is 600 control steps (30 simulated seconds). The reset distribution does not change during training. This is an easy local recovery task, not an all-arena or all-angle benchmark.

Using post-action center distance d and actual pusher-to-glyph surface gap g, both in pixels, and coverage C:

```
r = -.02*d/156 -.002*g/156 -.02*(1-C) -.001 + 10*success
```

Success is C >= .95 and ends the episode. There is no separate rotation term, action penalty, or potential difference. The five reward terms are logged independently. Physics remains object friction 1.4 and damping .12, observation remains state72 (including the existing 52-way letter encoding), and the action remains the relative 60-pixel waypoint. PPO settings are unchanged from the original trainer: gamma .999, GAE .95, learning rate 3e-4, entropy coefficient .005, 4 epochs, target KL .03, and separate [256,256] actor and critic networks. Reset distribution, reward and episode limit differ, so this is not a reward-only controlled ablation.

Run with an available GPU:

```
python -m rl.train_dense_t --font /path/to/Arial-Bold.ttf \
  --output runs/ppo_dense_T_small15_seed42 \
  --num-envs 200 --workers 50 --steps 5120000
```

Every 256,000 transitions, a deterministic policy is evaluated on the same 64 independently seeded starts (seed 314159). Initial untrained performance is also evaluated. Two consecutive results of at least 80% trigger a separate 256-case confirmation (seed 271828 + 256 times the evaluation interval index, so each confirmation has new cases). If confirmation also reaches 80%, the pilot stops and records `qualified_for_expansion=true`. No wider task starts automatically. Otherwise training continues to the budget, followed by a 256-case final test (seed 271828). These sample sizes provide pilot evidence, not a universal success guarantee. Fixed monitoring cases guide the stopping decision; confirmation cases are separate.

Each run keeps source snapshots and SHA-256 hashes, the font hash, configuration, checkpoints, per-episode reward component sums, per-rollout component means, TensorBoard events, CSV exports and per-case evaluation records. `curves.png` and `curves.pdf` are refreshed after every rollout update and completed evaluation. Panels show episode return (last 1,000 completed episodes), each component's per-transition mean, training and independent evaluation success, and coverage/distance diagnostics. `curve_service_status.json` records the latest completed rendering; plotting runs in the learner process, so no second watcher is needed. Failure or NaN optimization metrics terminate the run with a traceback in `status.json`.
