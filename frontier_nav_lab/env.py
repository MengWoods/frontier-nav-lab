"""Gymnasium adapters for frontier choices and normalized wheel commands."""

import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .navigation import FEATURES, SLOTS, Navigation
from .sim import BEAMS, DEFAULT_MAX_STEPS, DEFAULT_SPEED, LIDAR_RANGE, MAPS, WHEEL_ACCELERATION, Rewards, Simulator


class RobotEnv(gym.Env):
    def __init__(self, maps=MAPS, frontier=True, random_start=True, random_goal=True,
                 max_steps=DEFAULT_MAX_STEPS, rewards=None, fixed_layout=None, obstacle_count=None,
                 max_speed=DEFAULT_SPEED, wheel_acceleration=WHEEL_ACCELERATION):
        self.maps = tuple(maps)
        self.frontier = frontier
        self.random_start = random_start
        self.random_goal = random_goal
        self.max_steps = max_steps
        self.rewards = rewards or Rewards()
        self.fixed_layout = fixed_layout
        self.obstacle_count = obstacle_count
        self.max_speed = max_speed
        self.wheel_acceleration = wheel_acceleration
        size = SLOTS * FEATURES + 1 if frontier else BEAMS + 5
        self.observation_space = spaces.Box(-1, 1, shape=(size,), dtype=np.float32)
        self.action_space = spaces.Discrete(SLOTS) if frontier else spaces.Box(
            -1, 1, shape=(2,), dtype=np.float32)
        self.sim = None
        self.physics_steps = 0
        self.on_frame = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        name = options.get("map") or self.np_random.choice(self.maps)
        layout_seed = options.get("layout_seed")
        if layout_seed is None:
            layout_seed = self.fixed_layout
        if layout_seed is None:
            layout_seed = int(self.np_random.integers(2**31))
        pose_seed = int(self.np_random.integers(2**31))
        self.sim = Simulator(name, layout_seed, self.random_start, self.random_goal,
                             self.max_steps, self.rewards, pose_seed=pose_seed,
                             obstacle_count=options.get("obstacle_count", self.obstacle_count),
                             max_speed=self.max_speed, wheel_acceleration=self.wheel_acceleration)
        self.episode_reward = 0.0
        self.nav = Navigation(self.sim)
        self.layout_seed = layout_seed
        observation = self.observation()
        if self.on_frame:
            self.on_frame(None)
        return observation, self.info()

    def observation(self):
        if self.frontier:
            values = self.nav.options()
        else:
            sim = self.sim
            dx, dy = sim.goal[0] - sim.x, sim.goal[1] - sim.y
            values = [ray[0] / LIDAR_RANGE for ray in sim.lidar]
            values += [dx / sim.width, dy / sim.height, math.cos(sim.heading),
                       math.sin(sim.heading), sim.steps / sim.max_steps]
        return np.asarray(values, dtype=np.float32)

    def info(self):
        return {"map": self.sim.name, "layout_seed": self.layout_seed,
                "outcome": self.sim.outcome, "steps": self.sim.steps}

    def step(self, action):
        reward = 0.0
        if self.frontier:
            self.nav.select(int(action))
        while True:
            tick_reward = self.nav.tick(None if self.frontier else action)
            reward += tick_reward
            self.episode_reward += tick_reward
            self.physics_steps += 1
            if self.on_frame:
                self.on_frame(tick_reward)
            if not self.frontier or self.sim.outcome or self.nav.needs_choice():
                break
        outcome = self.sim.outcome
        return self.observation(), reward, outcome in ("goal", "collision"), outcome == "timeout", self.info()
