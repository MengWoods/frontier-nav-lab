# Frontier Nav Lab

A CPU-only navigation lab for comparing a rule-based frontier selector with a learned selector on a differential-drive robot. The robot gets its pose, the goal coordinates, and 48 simulated range measurements. Its exploration controllers build a fresh occupancy grid each episode and use that grid to plan routes. A local browser viewer displays the simulation in 3D.

## Ubuntu Quick Start

Run the commands below from the project directory. Use the existing Conda environment if you already have `py311`. For a fresh Conda setup, create it once with `conda create -n py311 python=3.11 pip`.

```bash
conda activate py311
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Launch the viewer in one terminal and open [http://127.0.0.1:8765](http://127.0.0.1:8765) in a browser. The server binds to loopback. Keep the terminal open.

```bash
conda activate py311
python -m frontier_nav_lab viewer
```

If port 8765 is already in use, open the URL above to check for an existing viewer. To start a separate instance, run `python -m frontier_nav_lab viewer --port 8766` and open [http://127.0.0.1:8766](http://127.0.0.1:8766).

In a second terminal, train on the U-shaped trap and run one frozen episode on a held-out switchback:

```bash
conda activate py311
python -m frontier_nav_lab train --algorithm frontier-ppo --preset short --seed 7 --out runs/frontier-ppo.zip
python -m frontier_nav_lab eval --checkpoint runs/frontier-ppo.zip --map test-switchback --seed 101 --episodes 1 --report runs/switchback.json --replay runs/switchback.replay.json
```

In the viewer, click **Refresh saved files**. Select **frontier-ppo.zip** under **Controller**, choose **Switchback (held out)**, leave the seed at **101** and the randomization boxes clear, then click **Play**. To watch the recorded CLI episode, select **switchback.replay.json** under **Recorded episode**. The report lists the outcome, return, and number of physics steps. The short preset runs 64 PPO decisions and is intended to check the workflow. Use longer runs and several seeds to measure learning.

## Viewer

The viewer opens in the **Furnished apartment** with **Full scene** on. Its bed, sofa, tables, counters, storage, and open door leaves have physical footprints that affect lidar and collisions. Turn off **Full scene** to see the occupancy grid grow from lidar. The display setting does not affect training or policy observations. This is a planar rigid-footprint simulator with a 3D viewer. Furniture is fixed, and the door leaves are fixed open.


- **Reset episode** applies the seed and start/goal options. Switching maps or checkpoints starts a fresh, paused episode. Replay uses the original recorded map and frame sequence.
- **Manual driving** enables independent wheel sliders, WASD or arrow keys, and paused 1 mm forward/back nudges. A differential-drive robot can turn to any heading, then drive forward or backward. Click the viewport after editing controls to use the keyboard. Click **Play** for continuous simulation or **Single step** for one 0.1-second physics update.
- Drag to orbit and scroll or use **+** and **−** to zoom. The camera keeps the same zoom while orbiting. **Top down** shows the full grid, and **Reset view** restores the starting angle and zoom. Green cells represent known free space, red cells indicate lidar hits, and the remaining floor cells are unknown. The display toggles control lidar, trajectory, occupancy, and the A* path.
- Playback supports pause, single-step, and speeds from 0.25× to 8×. **Watch training** adds speeds from 16× to 512×. At high speeds the viewer advances through multiple ticks per screen refresh, so use **Single step** to inspect an individual tick. Recorded episodes also support scrubbing. Use filenames ending in `.replay.json` for files you want the viewer to discover.
- Choose **Generate random map** for a fresh procedural floor plan. The seed reproduces the layout. **Moving obstacles** changes the count from 0 to 8 and resets the episode.
- Open **Training settings** to adjust the algorithm, episode tick limit, learning hyperparameters, and reward rules. Leave the policy decision limit blank to train continuously. Click **Start training** to train on the selected map and layout seed with the selected obstacle count, robot speed, and start and goal options. Training starts a new episode after a goal, collision, or timeout and keeps updating the same policy. Click **Stop and save** to end the run and save the current policy. PPO updates from completed rollouts.
- The viewer opens **Watch training** automatically. Each 0.1-second physics tick plays in order with the robot's pose, trajectory, tick reward, episode return, and PPO value estimate at the start of the current policy decision. A collision is highlighted before the next episode starts on the same layout. Use **Pause** and **Single step** to inspect individual ticks.
- Training and playback advance independently, so playback can continue after the checkpoint is saved. Viewer runs save a checkpoint and a per-tick `*.training.jsonl` trace. For CLI training, pass `--trace` to enable tick playback. Training runs with only a `*.training.json` progress file show periodic snapshots. Turn off **Watch training** to return to the simulator.
- **Robot speed limit (m/s)** applies when you reset the live episode. Leave it blank to use the checkpoint’s saved speed or the default **0.75 m/s**. Playback speed changes how quickly the viewer advances the simulation clock.
- The viewer reads from `runs/` by default. Change it with `viewer --runs PATH`. Keep checkpoint ZIPs beside their generated JSON metadata and load checkpoints from sources you trust.

## Training and evaluation presets

| Preset | Maps and placement | Default budget |
| --- | --- | --- |
| `train --preset short` | One fixed training layout with fixed poses. Default map is `u-trap`. | 64 policy decisions |
| `train --preset single` | One training map chosen with `--map`, using `--seed` for the layout. Optional `--random-start` and `--random-goal` sample placements each reset. | 100,000 policy decisions |
| `train --preset multi` | Samples one of the five training maps and a layout seed at each reset, with randomized starts and goals. | 100,000 policy decisions |
| `eval` | Cycles through four structurally held-out maps with deterministic policy inference. Default evaluation starts and goals are fixed. | Four episodes |

The training split contains `room`, `doorway`, `u-trap`, `maze`, `moving`, `warehouse`, `office`, `procedural`, and `apartment`. Maze carving, doorway position, and moving-obstacle phase depend on the layout seed where applicable. Evaluation uses `test-switchback`, `test-maze`, `test-moving`, and `test-procedural`. The held-out maze has a larger footprint, and the test switchbacks use layouts absent from the training split.

```bash
# Train on a procedural layout and evaluate on an unseen template with two obstacles.
python -m frontier_nav_lab train --preset single --algorithm frontier-ppo --map procedural --seed 7 --random-start --random-goal --obstacles 2 --steps 1024 --out runs/procedural-ppo.zip
python -m frontier_nav_lab eval --checkpoint runs/procedural-ppo.zip --map test-procedural --seed 101 --obstacles 2 --episodes 1 --replay runs/procedural-test.replay.json

# Multi-map frontier training and an identical held-out comparison.
python -m frontier_nav_lab train --preset multi --algorithm frontier-ppo --steps 20000 --out runs/frontier-multi.zip
python -m frontier_nav_lab eval --checkpoint runs/frontier-multi.zip --episodes 12 --seed 101 --report runs/frontier-eval.json
python -m frontier_nav_lab eval --episodes 12 --seed 101 --report runs/baseline-eval.json

# Continuous wheel-control presets.
python -m frontier_nav_lab train --preset multi --algorithm ppo --steps 20000
python -m frontier_nav_lab train --preset multi --algorithm sac --steps 20000
python -m frontier_nav_lab train --preset multi --algorithm recurrent-ppo --steps 20000
```

Training runs headless on one PyTorch CPU thread. Progress prints when training starts, periodically during the run, and at completion. Use `--log-every` to set the decision interval. Updates also publish an atomic snapshot for **Watch training** after up to roughly two seconds of rollout work. PPO rounds the decision budget up to a complete rollout. Frontier decisions can execute many physics steps while following a path. Continuous policies make one decision per physics step. The trainer saves a final checkpoint and periodic checkpoints at rollout boundaries using `--save-every` as the minimum decision interval. Evaluation reports success rate, collision and timeout counts, and physics steps for each successful episode. For a randomized evaluation, pass `--random-start --random-goal` to both algorithms and reuse the seed and episode count.

Each physics tick adds the step reward and `shaping × (previous goal distance − current goal distance)`. Goal arrival and collision add their terminal reward. Timeout uses only the tick reward. Use `--step-reward`, `--collision-penalty`, `--goal-reward`, `--shaping`, and `--max-steps` on either training or evaluation. Defaults are −0.02, −12, +24, 0.3, and 2,400 physics steps for new runs.

## Plug in an algorithm

- Use [RobotEnv](frontier_nav_lab/env.py) as a Gymnasium environment. With `frontier=True`, it presents eight ranked frontier slots and a known-goal-path flag. Each slot contains a validity flag, path distance, goal distance, adjacent unknown count, visits, and baseline score. Select a slot with an integer action. An index beyond the number of available choices wraps to an available slot. The baseline uses slot zero, and frontier PPO can select any slot. A known path to the goal takes priority for both.
- With `frontier=False`, the policy receives normalized lidar ranges, world-frame goal offset, heading sine and cosine, and elapsed episode fraction. Send two wheel commands in `[-1, 1]` with a default maximum magnitude of 0.75 m/s per wheel. Set `--max-speed` on training or evaluation to override the limit (0.05–2.0 m/s). Wheels ramp toward the commanded speed at 1.5 m/s². The lidar mast visualizes the same simulated 48-beam range sensor used by the policy. Checkpoints created before the speed setting retain their original 2 m/s limit and immediate wheel response. The same physics and episode termination rules apply. Recurrent PPO carries LSTM state across steps and resets it at episode boundaries.
- For frozen playback, adapt a custom inference method at [Episode.predict](frontier_nav_lab/runner.py). This method returns a frontier index or a pair of wheel commands and is used by both the viewer and CLI evaluator. To register a native checkpoint format, add its loader in `load_checkpoint` and register its action type alongside the existing algorithm names.
- [Navigation](frontier_nav_lab/navigation.py) updates free and occupied cells from lidar and pose, ranks reachable frontiers, and builds A* paths through known free cells. Frontier visit counts persist for the episode and encourage the explorer to try another route. The moving obstacle is sensed through lidar and can still cause collisions between decisions. The simulator uses ideal pose and range measurements and a circular footprint. World coordinates, wheel motion, wall collisions, and lidar intersections are continuous in meters. The office, warehouse, and procedural layouts use fractional coordinates for walls and fixtures. Legacy layouts retain their original orthogonal wall geometry. The occupancy grid belongs to the frontier controller and approximates the sensor observations for planning.

Use `python -m frontier_nav_lab train --help` and `python -m frontier_nav_lab eval --help` to see CLI options.

## Observed verification

The Quick Start ran on Ubuntu 26.10 in the `py311` Conda environment with Python 3.11.18, PyTorch 2.15.0+cpu, and Stable-Baselines3 2.9.0. The short run completed 64 policy decisions and 3,506 physics steps in 0.21 seconds of training time, excluding startup. Chrome loaded the checkpoint, switched to the held-out switchback, and matched the CLI replay at 217 steps with a goal arrival. Manual wheel controls, orbit, zoom, top-down view, pause, single-step, and replay playback also worked in Chrome.

In the original five-map training suite, a 512-decision randomized frontier PPO run and the baseline were evaluated on the same twelve held-out episodes with seeds 101–112:

| Controller | Success | Collisions | Timeouts | Mean physics steps on success |
| --- | ---: | ---: | ---: | ---: |
| Rule-based frontier | 12 / 12 | 0 | 0 | 365.0 |
| Frontier PPO | 9 / 12 | 2 | 1 | 497.9 |

The baseline performed better in this comparison. Single-map training and periodic checkpoint saving also passed. After 1,024 decisions each, continuous PPO and SAC timed out in a 100-step held-out smoke run, and recurrent PPO collided after 32 steps. All three checkpoints loaded and executed.

With the continuous geometry implementation, a 64-decision frontier PPO smoke checkpoint also reached the held-out procedural goal in 320 steps at seed 101 with two moving obstacles. The 1,024-decision procedural training example above reached the same goal in 505 steps. Both trials had zero collisions and zero timeouts.

With the adjustable drivetrain, a 0.65 m/s apartment PPO smoke job printed progress every 16 decisions and saved its snapshot for the browser. The frozen policy reached the held-out switchback goal in 1,251 physics steps. Chrome also followed a separate training job while it was running and showed its completion.
