"""Fixed-distribution T pilot with directly interpretable reward terms."""
import math
import numpy as np
from shapely.geometry import Point
from shapely.ops import nearest_points
from .env import OnlineLetterEnv
from push_any_letter.geometry import make_glyph, transform

TERMS = ('center', 'contact', 'overlap', 'time', 'success')


def reward_terms(distance, gap, coverage, success):
    return dict(center=-.02*distance/156., contact=-.002*gap/156.,
                overlap=-.02*(1.-coverage), time=-.001, success=10.*bool(success))


class DenseTEnv(OnlineLetterEnv):
    def __init__(self, font_path=None, max_episode_steps=600, **kwargs):
        super().__init__(font_path=font_path, max_episode_steps=max_episode_steps,
                         curriculum=True, **kwargs)

    def reset(self, *, seed=None, options=None):
        opts = dict(options or {})
        opts.update(letter='T', goal_angle=0., full=False)
        obs, info = super().reset(seed=seed, options=opts)
        self.term_sums = dict.fromkeys(TERMS, 0.)
        self.initial_coverage = info['coverage']
        return obs, info

    def _sample(self, letter, goal_angle, full):
        rng = self.np_random
        glyph = make_glyph('T', self.base.font_path)
        goal = np.array([320., 320., 0.])
        target = transform(glyph.geometry, goal)
        for _ in range(1000):
            angle = rng.uniform(-math.pi/12, math.pi/12)
            radius, direction = 80*np.sqrt(rng.uniform()), rng.uniform(0, 2*math.pi)
            xy = goal[:2] + radius*np.array([np.cos(direction), np.sin(direction)])
            pose = np.array([*xy, angle])
            geom = transform(glyph.geometry, pose)
            if geom.intersection(target).area/glyph.geometry.area < .95:
                break
        else:
            raise RuntimeError('Could not sample a non-successful T reset')
        for _ in range(1000):
            theta = rng.uniform(0, 2*math.pi)
            far = xy + 500*np.array([np.cos(theta), np.sin(theta)])
            boundary = np.array(nearest_points(geom, Point(far))[0].coords[0])
            direction = far-boundary
            direction /= np.linalg.norm(direction)
            agent = boundary + direction*(20+rng.uniform(0, 12))
            if np.all((agent >= 44) & (agent <= 596)) and geom.distance(Point(agent)) >= 20-1e-8:
                break
        else:
            raise RuntimeError('Could not sample a separated pusher')
        return dict(letter='T', initial_object_pose=pose, initial_agent_pos=agent, goal_pose=goal)

    def step(self, action):
        action = np.asarray(action, np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Expected two finite action values')
        action = np.clip(action, -1, 1)
        b = self.base
        _, _, terminated, truncated, info = b.step(np.array(b.agent.position)+60*action)
        geom = transform(b.glyph.geometry, (*b.block.position, b.block.angle))
        distance = float(np.linalg.norm(np.array(b.block.position)-b.goal_pose[:2]))
        gap = max(0., geom.distance(Point(*b.agent.position))-b.pusher_radius)
        terms = reward_terms(distance, gap, info['coverage'], terminated)
        reward = sum(terms.values())
        self.episode_return += reward
        for key in TERMS:
            self.term_sums[key] += terms[key]
        info.update(reward_terms=terms, center_distance_px=distance, contact_gap_px=gap,
                    full_start=False, initial_coverage=self.initial_coverage)
        if terminated or truncated:
            info['episode'] = dict(r=self.episode_return, l=b.steps)
            info['reward_term_sums'] = dict(self.term_sums)
        return self._obs(info), reward, terminated, truncated, info
