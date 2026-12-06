"""Command line entry points for the navigation lab."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

from .runner import (Episode, FRONTIER_ALGORITHMS, LEARNED_ALGORITHMS,
                     algorithm_class, load_checkpoint, metadata_path, robot_settings)
from .sim import MAPS, SPLITS, DT, MAX_OBSTACLES, Rewards


def rewards_from(args):
    return Rewards(args.step_reward, args.collision_penalty, args.goal_reward, args.shaping)


def train(args):
    print(f"Starting {args.algorithm} training on CPU ({args.preset} preset).", flush=True)
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from .env import RobotEnv

    torch.set_num_threads(1)
    single = args.preset != "multi"
    short = args.preset == "short"
    total = None if args.continuous else args.steps or (64 if short else 100_000)
    frontier = args.algorithm == "frontier-ppo"
    maps = (args.map,) if single else MAPS
    default_speed, acceleration, default_steps = robot_settings()
    env = RobotEnv(maps, frontier, args.random_start or not single,
                   args.random_goal or not single, args.max_steps or default_steps, rewards_from(args),
                   fixed_layout=args.seed if single else None, obstacle_count=args.obstacles,
                   max_speed=args.max_speed or default_speed, wheel_acceleration=acceleration)
    output = Path(args.out or f"runs/{args.algorithm}.zip").with_suffix(".zip")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"algorithm": args.algorithm, "preset": args.preset, "maps": maps,
                "seed": args.seed, "max_speed": env.max_speed,
                "wheel_acceleration": env.wheel_acceleration, "max_steps": env.max_steps}
    rollout = args.rollout_steps or (16 if short else 256)
    if total is not None:
        rollout = min(rollout, total)
    if args.algorithm == "sac":
        kwargs = {"learning_starts": args.learning_starts if args.learning_starts is not None
                  else (16 if short else 1000),
                  "batch_size": args.batch_size or (32 if short else 256),
                  "buffer_size": args.buffer_size or min(100_000, total or 100_000)}
    else:
        kwargs = {"n_steps": rollout, "batch_size": min(args.batch_size or 64, rollout),
                  "n_epochs": args.epochs or (3 if short else 10)}
    kwargs.update(learning_rate=args.learning_rate, gamma=args.gamma)
    metadata.update(hyperparameters=kwargs, rewards=asdict(env.rewards), decision_limit=total)
    cls = algorithm_class(args.algorithm)
    model = cls("MlpLstmPolicy" if args.algorithm == "recurrent-ppo" else "MlpPolicy",
                Monitor(env), device="cpu", seed=args.seed, **kwargs)
    started = time.monotonic()
    budget = total
    if total is not None and args.algorithm != "sac":
        budget = math.ceil(total / rollout) * rollout
    progress_file = output.with_suffix(".training.json")
    trace = output.with_suffix(".training.jsonl").open("w") if args.trace else None
    frames = []
    episode_number = 0
    if trace:
        visual = Episode(env, args.algorithm)

        def capture(reward):
            nonlocal episode_number
            visual.reward = env.episode_reward
            event = {"frame": visual.frame(), "tick_reward": reward}
            if reward is None:
                episode_number += 1
                event["scene"] = visual.scene()
            event["episode"] = episode_number
            frames.append(event)

        env.on_frame = capture
    limit = f"{budget:,} decisions" if budget is not None else "continuous"
    print(f"Budget {limit} · wheel limit {env.max_speed:.2f} m/s · {progress_file}", flush=True)

    def save(model, path):
        model.save(path)
        metadata_path(path).write_text(json.dumps(metadata, indent=2) + "\n")

    class TrainingProgress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last_saved = 0
            self.last_logged = 0
            self.last_at = started
            self.counts = dict.fromkeys(("goal", "collision", "timeout"), 0)
            self.stopped = False

        def publish(self, status):
            episode = Episode(env, args.algorithm) if trace is None and env.sim is not None else None
            if episode is not None:
                episode.reward = env.episode_reward
            elapsed = max(time.monotonic() - started, 0.001)
            record = {"status": status, "checkpoint": output.name,
                      "algorithm": args.algorithm, "decisions": self.num_timesteps,
                      "budget": budget, "physics_steps": env.physics_steps, "outcomes": self.counts,
                      "elapsed": round(elapsed, 2)}
            if trace:
                record["trace"] = True
            if args.stop_file == output.with_suffix(".stop"):
                record["managed"] = True
            if episode:
                record.update(scene=episode.scene(), frame=episode.frame(),
                              trajectory=env.sim.trajectory)
            temporary = progress_file.with_suffix(f".{os.getpid()}.tmp")
            write_json(temporary, record)
            temporary.replace(progress_file)
            self.last_logged = self.num_timesteps
            self.last_at = time.monotonic()
            counts = self.counts
            print(f"[{status}] {self.num_timesteps:,} decisions ({limit}) · "
                  f"{env.physics_steps:,} physics steps · goals {counts['goal']} · "
                  f"collisions {counts['collision']} · timeouts {counts['timeout']} · "
                  f"{self.num_timesteps / elapsed:,.0f} decisions/s", flush=True)

        def _on_training_start(self):
            if self.num_timesteps == 0:
                self.flush_frames(None)
                self.publish("training")

        def flush_frames(self, value):
            if not trace:
                return
            for event in frames:
                event["decision"] = self.num_timesteps
                if event["tick_reward"] is not None and value is not None:
                    event["policy_value"] = value
                trace.write(json.dumps(event, separators=(",", ":")) + "\n")
            trace.flush()
            frames.clear()

        def _on_rollout_start(self):
            if self.num_timesteps and self.num_timesteps - self.last_saved >= args.save_every:
                path = output.with_name(f"{output.stem}-{self.num_timesteps}.zip")
                save(self.model, path)
                print(f"Checkpoint saved to {path}", flush=True)
                self.last_saved = self.num_timesteps

        def _on_step(self):
            values = self.locals.get("values")
            self.flush_frames(values.item() if trace and values is not None else None)
            for info in self.locals.get("infos", ()):
                outcome = info.get("outcome")
                if outcome in self.counts:
                    self.counts[outcome] += 1
            if (self.num_timesteps - self.last_logged >= args.log_every
                    or time.monotonic() - self.last_at >= 2.0):
                self.publish("training")
            self.stopped = args.stop_file is not None and args.stop_file.exists()
            return not self.stopped

    callback = TrainingProgress()
    try:
        if total is not None:
            model.learn(total_timesteps=total, callback=callback)
        else:
            # Keep the model, optimizer and environment state across learning calls.
            chunk = 256 if args.algorithm == "sac" else rollout
            while not callback.stopped:
                model.learn(total_timesteps=chunk, callback=callback, reset_num_timesteps=False)
        save(model, output)
    except KeyboardInterrupt:
        if not args.continuous:
            callback.publish("interrupted")
            raise SystemExit(130) from None
        callback.stopped = True
        save(model, output)
    except Exception:
        callback.publish("failed")
        raise
    finally:
        if trace:
            trace.close()
    callback.publish("stopped" if callback.stopped else "finished")
    elapsed = time.monotonic() - started
    print(f"Saved {output} after {model.num_timesteps} policy decisions in {elapsed:.2f} s on CPU.")
    print(f"Simulated {env.physics_steps} physics steps at {env.physics_steps * DT / elapsed:.1f}× real time.")


def evaluate(args):
    from .env import RobotEnv
    algorithm, model = load_checkpoint(args.checkpoint) if args.checkpoint else ("baseline", None)
    if args.replay and args.episodes != 1:
        raise ValueError("A replay records one episode. Set --episodes 1.")
    max_speed, acceleration, max_steps = robot_settings(args.checkpoint)
    counts = dict.fromkeys(("goal", "collision", "timeout"), 0)
    goal_steps = []
    results = []
    started = time.monotonic()
    for i in range(args.episodes):
        maps = SPLITS["test"]
        name = args.map or maps[i % len(maps)]
        seed = (args.seed + i) % 2**32
        env = RobotEnv((name,), algorithm in FRONTIER_ALGORITHMS, args.random_start,
                       args.random_goal, args.max_steps or max_steps, rewards_from(args), obstacle_count=args.obstacles,
                       max_speed=args.max_speed or max_speed, wheel_acceleration=acceleration)
        env.reset(seed=seed, options={"map": name, "layout_seed": seed})
        episode = Episode(env, algorithm, model)
        frames = [episode.frame()] if args.replay else None
        while not env.sim.outcome:
            episode.tick()
            if frames is not None:
                frames.append(episode.frame())
        result = env.info() | {"seed": seed, "reward": round(episode.reward, 3)}
        print(json.dumps(result))
        results.append(result)
        counts[env.sim.outcome] += 1
        if env.sim.outcome == "goal":
            goal_steps.append(env.sim.steps)
        if args.replay:
            write_json(args.replay, {"scene": episode.scene(), "frames": frames})
    wall_time = time.monotonic() - started
    summary = {"algorithm": algorithm, "episodes": len(results), "success_rate": counts["goal"] / len(results),
               "goals": counts["goal"], "collisions": counts["collision"], "timeouts": counts["timeout"],
               "steps_to_goal": goal_steps,
               "mean_steps_to_goal": sum(goal_steps) / len(goal_steps) if goal_steps else None,
               "wall_seconds": round(wall_time, 3),
               "simulation_speedup": round(sum(result["steps"] for result in results) * DT / wall_time, 2)}
    print(json.dumps(summary))
    if args.report:
        write_json(args.report, {"summary": summary, "episodes": results})


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


def positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return count


def seed_value(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("must be between 0 and 4294967295")
    return seed


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("must be finite")
    return result


def learning_rate(value):
    rate = finite_float(value)
    if not 0 < rate <= 1:
        raise argparse.ArgumentTypeError("must be greater than zero and at most one")
    return rate


def discount(value):
    gamma = finite_float(value)
    if not 0 <= gamma <= 1:
        raise argparse.ArgumentTypeError("must be between zero and one")
    return gamma


def wheel_speed(value):
    speed = finite_float(value)
    if not 0.05 <= speed <= 2.0:
        raise argparse.ArgumentTypeError("must be between 0.05 and 2.0 m/s")
    return speed


def episode_options(parser, seed):
    parser.add_argument("--seed", type=seed_value, default=seed)
    parser.add_argument("--max-steps", type=positive)
    parser.add_argument("--max-speed", type=wheel_speed, help="Wheel speed limit in m/s (0.05–2.0)")
    parser.add_argument("--obstacles", type=int, choices=range(MAX_OBSTACLES + 1),
                        help="Override the map default moving obstacle count")
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--random-goal", action="store_true")
    parser.add_argument("--step-reward", type=finite_float, default=-0.02)
    parser.add_argument("--collision-penalty", type=finite_float, default=-12)
    parser.add_argument("--goal-reward", type=finite_float, default=24)
    parser.add_argument("--shaping", type=finite_float, default=0.3)


def main():
    parser = argparse.ArgumentParser(description="Frontier navigation lab")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a CPU policy and save checkpoints")
    training.add_argument("--preset", choices=("short", "single", "multi"), default="short")
    training.add_argument("--algorithm", choices=LEARNED_ALGORITHMS, default="frontier-ppo")
    training.add_argument("--map", choices=MAPS, default="u-trap")
    duration = training.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=positive, help="Policy decisions, rounded up to a rollout for PPO")
    duration.add_argument("--continuous", action="store_true", help="Train until stopped")
    training.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    training.add_argument("--learning-rate", type=learning_rate, default=0.0003)
    training.add_argument("--gamma", type=discount, default=0.99)
    training.add_argument("--batch-size", type=positive)
    training.add_argument("--rollout-steps", type=positive, help="PPO decisions per update")
    training.add_argument("--epochs", type=positive, help="PPO passes per update")
    training.add_argument("--learning-starts", type=int, help="SAC decisions before updates")
    training.add_argument("--buffer-size", type=positive, help="SAC replay capacity")
    training.add_argument("--log-every", type=positive, default=1000, help="Maximum decisions between progress updates")
    training.add_argument("--save-every", type=positive, default=5000)
    training.add_argument("--out", help="Defaults to runs/<algorithm>.zip")
    training.add_argument("--trace", action="store_true", help="Record every physics tick for viewer playback")
    episode_options(training, 7)
    evaluation = commands.add_parser("eval", help="Evaluate a frozen checkpoint on held-out maps")
    evaluation.add_argument("--checkpoint", help="Defaults to the rule-based baseline")
    evaluation.add_argument("--map", choices=SPLITS["test"])
    evaluation.add_argument("--episodes", type=positive, default=len(SPLITS["test"]))
    evaluation.add_argument("--report")
    evaluation.add_argument("--replay")
    episode_options(evaluation, 101)
    viewer = commands.add_parser("viewer", help="Launch the interactive 3D viewer")
    viewer.add_argument("--port", type=positive, default=8765)
    viewer.add_argument("--runs", default="runs")
    args = parser.parse_args()
    if args.command == "train":
        if args.algorithm != "sac" and 1 in (args.steps, args.rollout_steps, args.batch_size):
            parser.error("PPO requires at least two rollout decisions and a batch size of at least two.")
        if args.learning_starts is not None and args.learning_starts < 0:
            parser.error("SAC warmup must be zero or more decisions.")
        train(args)
    elif args.command == "eval":
        evaluate(args)
    else:
        from .viewer import serve
        serve(args.port, args.runs)


if __name__ == "__main__":
    main()
