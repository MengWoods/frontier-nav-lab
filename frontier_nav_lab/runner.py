"""Shared frozen-policy execution for the CLI and the viewer."""

from pathlib import Path
import json

from .sim import DEFAULT_MAX_STEPS, DEFAULT_SPEED, WHEEL_ACCELERATION

FRONTIER_ALGORITHMS = ("baseline", "frontier-ppo")
LEARNED_ALGORITHMS = ("frontier-ppo", "ppo", "sac", "recurrent-ppo")


def algorithm_class(algorithm):
    if algorithm == "recurrent-ppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    from stable_baselines3 import PPO, SAC
    return SAC if algorithm == "sac" else PPO


def metadata_path(path):
    return Path(path).with_suffix(".json")


def robot_settings(path=None):
    if path is None:
        return DEFAULT_SPEED, WHEEL_ACCELERATION, DEFAULT_MAX_STEPS
    metadata = json.loads(metadata_path(path).read_text())
    return (metadata.get("max_speed", 2.0), metadata.get("wheel_acceleration"),
            metadata.get("max_steps", 1200))


def load_checkpoint(path):
    path = Path(path).with_suffix(".zip")
    metadata = json.loads(metadata_path(path).read_text())
    algorithm = metadata["algorithm"]
    if algorithm not in LEARNED_ALGORITHMS:
        raise ValueError(f"Unknown checkpoint algorithm: {algorithm}")
    import torch
    torch.set_num_threads(1)
    return algorithm, algorithm_class(algorithm).load(path, device="cpu")


class Episode:
    def __init__(self, env, algorithm, model=None):
        self.env = env
        self.algorithm = algorithm
        self.model = model
        self.policy_state = None
        self.first = True
        self.reward = 0.0
        self.choose = True

    def predict(self):
        if self.model is None:
            return 0
        observation = self.env.observation()
        if self.algorithm == "recurrent-ppo":
            import numpy as np
            action, self.policy_state = self.model.predict(
                observation, state=self.policy_state,
                episode_start=np.array([self.first]), deterministic=True)
            self.first = False
        else:
            action, _ = self.model.predict(observation, deterministic=True)
        return action

    def tick(self, manual=None, precise=False):
        env = self.env
        if env.sim.outcome:
            return
        if manual is not None:
            env.nav.path.clear()
            self.choose = True
            reward = env.nav.tick(manual, precise=precise)
        elif self.algorithm in FRONTIER_ALGORITHMS:
            if self.choose:
                if self.model is None:
                    env.nav.options()
                env.nav.select(int(self.predict()))
            reward = env.nav.tick()
            self.choose = env.nav.needs_choice()
        else:
            reward = env.nav.tick(self.predict())
        self.reward += reward

    def frame(self):
        sim, nav = self.env.sim, self.env.nav
        return {
            "pose": [sim.x, sim.y, sim.heading], "obstacles": sim.obstacles(),
            "lidar": [beam[1] for beam in sim.lidar], "steps": sim.steps,
            "outcome": sim.outcome, "reward": round(self.reward, 2),
            "wheel_speeds": sim.wheel_speeds,
            "travel": sim.travel,
            "free": sorted(nav.free), "blocked": sorted(nav.blocked),
            "path": [nav.waypoint(cell) for cell in nav.path],
        }

    def scene(self):
        sim = self.env.sim
        return {"map": sim.name, "width": sim.width, "height": sim.height,
                "wall_rectangles": sim.walls, "fixtures": sim.fixtures, "goal": sim.goal,
                "algorithm": self.algorithm, "layout_seed": self.env.layout_seed,
                "max_speed": sim.max_speed}
