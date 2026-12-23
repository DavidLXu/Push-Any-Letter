# T-only PPO with ManiSkill-style reward

Uses our original 2D PushLetterEnv, not ManiSkill simulation. No demonstrations or pretraining. All starts use the original full random-start distribution, center goal with random orientation; no curriculum. Physics remains friction 1.4 / 0.6, damping 0.12, 20 Hz control. Success is 95% coverage, not ManiSkill's 90%.

Reward is the official PushT pose-based dense formula divided by 3: rotation weight 0.5, squared tanh position weight 0.5, sqrt tanh pusher-to-object-center distance weight 0.05. Success gives 1. Distances are converted using 780 px/m (156 px nominal glyph scale = 0.2 m). This is an explicit adaptation, not an exact ManiSkill reproduction. No potential difference, step cost or action cost.

PPO: 25,600,000 steps, 128 environments / 32 CPU workers, seed 42, gamma 0.99, rollout 128, minibatch 2048, four epochs, learning rate 0.0003, entropy 0.005, target KL 0.03. Existing 72-dimensional privileged state and relative waypoint actions are retained. Fixed 52-case evaluation every 1,024,000 steps; independent final 520-case test. Six preselected test seeds generate videos, without selecting successes.
