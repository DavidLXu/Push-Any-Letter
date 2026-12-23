import os
import math
import numpy as np
import pytest
from shapely.geometry import Point
from push_any_letter.geometry import transform
from rl.dense_t import DenseTEnv, reward_terms

FONT = os.environ.get('PUSH_LETTER_FONT')


def test_reward_direction_and_nonterminal_bound():
    def r(d, g, c):
        return sum(reward_terms(d, g, c, False).values())
    assert r(40, 10, .4) > r(80, 10, .4)
    assert r(40, 0, .4) > r(40, 10, .4)
    assert r(40, 10, .8) > r(40, 10, .4)
    assert r(0, 0, 1) == pytest.approx(-.001)
    assert reward_terms(0,0,1,True)['success'] == 10.


def test_fixed_distribution_and_post_action_reward():
    env = DenseTEnv(font_path=FONT, max_episode_steps=3)
    try:
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            b = env.base
            assert b.letter == 'T' and obs[:52].sum() == 1 and obs[19] == 1
            assert abs(b.block.angle) <= math.pi/12
            assert np.linalg.norm(np.array(b.block.position)-[320,320]) <= 80+1e-6
            assert info['coverage'] < .95
            geom = transform(b.glyph.geometry, (*b.block.position, b.block.angle))
            gap = geom.distance(Point(*b.agent.position))-b.pusher_radius
            assert 4-1e-6 <= gap <= 16+1e-6
            bounds = geom.bounds
            assert min(bounds[:2]) >= 60 and max(bounds[2:]) <= 580
            total = 0.
            for _ in range(3):
                _, reward, term, trunc, info = env.step([.3,-.2])
                g = transform(b.glyph.geometry, (*b.block.position,b.block.angle))
                d = np.linalg.norm(np.array(b.block.position)-b.goal_pose[:2])
                gap = max(0,g.distance(Point(*b.agent.position))-b.pusher_radius)
                expected = sum(reward_terms(d,gap,info['coverage'],term).values())
                assert reward == pytest.approx(expected)
                total += reward
                if term or trunc:
                    assert sum(info['reward_term_sums'].values()) == pytest.approx(total)
                    break
            assert term or trunc
    finally:
        env.close()


def test_dense_vector_time_limit_contract():
    from rl.vec_env import GroupedVecEnv
    env = GroupedVecEnv(4,2,variant='dense_t',font_path=FONT,max_episode_steps=1)
    try:
        env.seed(700)
        env.reset()
        _, rewards, dones, infos = env.step(np.zeros((4,2)))
        assert dones.all()
        for reward, info in zip(rewards, infos):
            assert info['TimeLimit.truncated']
            assert info['terminal_observation'].shape == (72,)
            assert reward == pytest.approx(sum(info['reward_term_sums'].values()))
    finally:
        env.close()
