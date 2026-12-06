"""Continuous planar differential-drive simulation."""

from dataclasses import dataclass
import math
import random

MAPS = ("room", "doorway", "u-trap", "maze", "moving", "warehouse", "office", "procedural",
        "apartment")
SPLITS = {"train": MAPS, "test": ("test-switchback", "test-maze", "test-moving", "test-procedural")}
DT = 0.1
DEFAULT_SPEED = 0.75
DEFAULT_MAX_STEPS = 2400
WHEEL_ACCELERATION = 1.5
RADIUS = 0.24
LIDAR_RANGE = 6.0
BEAMS = 48
MAX_OBSTACLES = 8


@dataclass
class Rewards:
    step: float = -0.02
    collision: float = -12.0
    goal: float = 24.0
    shaping: float = 0.3


def center(cell):
    return cell[0] + 0.5, cell[1] + 0.5


def cell_at(x, y):
    return math.floor(x), math.floor(y)


def neighbors(cell):
    x, y = cell
    return ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1))


def generate(name, seed):
    rng = random.Random(seed)
    held_out = name.startswith("test-")
    width, height = (21, 17) if held_out else (17, 13)
    walls = {(x, y) for x in range(width) for y in range(height)
             if x in (0, width - 1) or y in (0, height - 1)}
    start, goal = (2, height // 2), (width - 3, height // 2)
    if name == "doorway":
        opening = rng.randrange(2, height - 2)
        walls.update((width // 2, y) for y in range(1, height - 1) if y != opening)
    elif name == "u-trap":
        walls.update((x, y) for x in range(3, 10) for y in (3, 9))
        walls.update((9, y) for y in range(4, 9))
        start = (6, 6)
    elif name.endswith("maze"):
        carved = {(1, 1)}
        stack = [(1, 1)]
        while stack:
            x, y = stack[-1]
            options = [(a, b) for a, b in ((x+2,y), (x-2,y), (x,y+2), (x,y-2))
                       if 0 < a < width - 1 and 0 < b < height - 1 and (a,b) not in carved]
            if options:
                a, b = rng.choice(options)
                carved.update(((a, b), ((a + x) // 2, (b + y) // 2)))
                stack.append((a, b))
            else:
                stack.pop()
        walls = {(x, y) for x in range(width) for y in range(height)} - carved
        start, goal = (1, 1), (width - 2, height - 2)
    elif name.startswith("test-"):
        for x, opening in ((7, 3), (13, 12)):
            opening += rng.choice((-1, 0, 1))
            walls.update((x, y) for y in range(1, height - 1) if abs(y - opening) > 1)
    return width, height, walls, start, goal


def continuous_layout(name, seed, width, height):
    """Build surveyed-style walls and fixtures with arbitrary metric coordinates."""
    rng = random.Random(seed)
    t = 0.18
    rectangles = [(0, 0, width, t), (0, height - t, width, height),
                  (0, t, t, height - t), (width - t, t, width, height - t)]
    if name == "apartment":
        rectangles.extend(((8.1, t, 8.32, 3.2), (8.1, 5.35, 8.32, 8.2),
                           (8.1, 10.45, 8.32, height - t), (8.32, 6.85, width - t, 7.07)))
    elif name == "warehouse":
        for x in (4.35, 7.6, 11.15):
            for y in (2.1, 7.55):
                rectangles.append((x, y, x + 0.85, y + 3.4))
    elif name == "office":
        for x, opening in ((5.2, 3.5), (11.4, 9.5)):
            rectangles.extend(((x, t, x + t, opening - 1.15),
                               (x, opening + 1.15, x + t, height - t)))
        rectangles.extend(((2.15, 8.25, 3.55, 9.52), (7.12, 4.18, 8.72, 5.42)))
    else:
        count = 3 if name.startswith("test-") else 2
        for index in range(count):
            x = (index + 1) * width / (count + 1) + rng.uniform(-0.45, 0.45)
            opening = rng.uniform(2.1, height * 0.43)
            if index % 2:
                opening = height - opening
            half_gap = rng.uniform(1.25, 1.65)
            thickness = rng.uniform(0.16, 0.36)
            rectangles.extend(((x, t, x + thickness, opening - half_gap),
                               (x, opening + half_gap, x + thickness, height - t)))
        for x in (2.0, width - 3.6):
            y = rng.uniform(2.1, height * 0.34)
            rectangles.append((x, y, x + rng.uniform(0.8, 1.4), y + 0.72))
    return rectangles


APARTMENT_FIXTURES = (
    ("sofa", (0.65, 1.05, 4.1, 2.45)),
    ("coffee table", (1.55, 3.37, 3.75, 4.45)),
    ("bookcase", (0.35, 9.02, 1.12, 12.35)),
    ("dining table", (3.4, 9.0, 5.95, 10.5)),
    ("counter", (10.05, 0.4, 15.92, 1.48)),
    ("bed", (12.52, 8.02, 15.75, 10.16)),
    ("nightstand", (14.84, 10.4, 15.75, 11.32)),
    ("wardrobe", (10.04, 11.52, 13.42, 12.59)),
    ("door", (8.27, 3.13, 9.75, 3.27)),
    ("door", (8.27, 8.13, 9.75, 8.27)),
)


def ray_box(x, y, dx, dy, box):
    left, low, right, high = box
    if (not dx and not left <= x <= right) or (not dy and not low <= y <= high):
        return math.inf
    ax, bx = sorted(((left - x) / dx, (right - x) / dx)) if dx else (-math.inf, math.inf)
    ay, by = sorted(((low - y) / dy, (high - y) / dy)) if dy else (-math.inf, math.inf)
    enter, leave = max(ax, ay, 0), min(bx, by)
    return enter if enter <= leave else math.inf


class Simulator:
    def __init__(self, name="room", seed=0, random_start=False, random_goal=False,
                 max_steps=DEFAULT_MAX_STEPS, rewards=None, pose_seed=None, obstacle_count=None,
                 max_speed=DEFAULT_SPEED, wheel_acceleration=WHEEL_ACCELERATION):
        self.name = name
        self.width, self.height, tiles, start, goal = generate(name, seed)
        self.fixtures = APARTMENT_FIXTURES if name == "apartment" else ()
        if self.fixtures:
            goal = (11, 9)
        if name in ("warehouse", "office", "procedural", "test-procedural", "apartment"):
            self.walls = continuous_layout(name, seed, self.width, self.height)
        else:
            self.walls = [(x, y, x + 1, y + 1) for x, y in sorted(tiles)]
        self.buckets = {}
        for wall in self.walls + [bounds for _, bounds in self.fixtures]:
            x0, y0, x1, y1 = wall
            for x in range(math.floor(x0), math.ceil(x1)):
                for y in range(math.floor(y0), math.ceil(y1)):
                    self.buckets.setdefault((x, y), []).append(wall)
        rng = random.Random(seed)
        default_count = int(name.endswith("moving"))
        count = default_count if obstacle_count is None else obstacle_count
        if not 0 <= count <= MAX_OBSTACLES:
            raise ValueError(f"Moving obstacle count must be between 0 and {MAX_OBSTACLES}.")
        self.fixed_start = center(start)
        self.patrols = self.make_patrols(rng, count)
        if pose_seed is not None:
            rng = random.Random(pose_seed)
        start, goal = center(start), center(goal)
        if random_start:
            start = self.sample_pose(rng, goal)
        if random_goal:
            goal = self.sample_pose(rng, start)
        self.x, self.y = start
        self.heading = rng.uniform(-math.pi, math.pi) if random_start else 0.0
        self.goal = goal
        if not math.isfinite(max_speed) or not 0.05 <= max_speed <= 2.0:
            raise ValueError("Maximum wheel speed must be between 0.05 and 2.0 m/s.")
        self.max_speed = max_speed
        self.wheel_acceleration = wheel_acceleration
        self.wheel_speeds = (0.0, 0.0)
        self.max_steps = max_steps
        self.rewards = rewards or Rewards()
        self.steps = 0
        self.outcome = None
        self.trajectory = [(self.x, self.y)]
        self.travel = []
        self.lidar = self.scan()

    def sample_pose(self, rng, other):
        while True:
            x = rng.uniform(RADIUS, self.width - RADIUS)
            y = rng.uniform(RADIUS, self.height - RADIUS)
            if math.dist((x, y), other) > 0.65 and not self.collision(x, y, 0):
                return x, y

    def make_patrols(self, rng, count):
        patrols = []
        if count and self.name.endswith("moving"):
            patrols.append((self.width // 2 + 0.5, self.height / 2,
                            self.height / 2 - 2, 0.65, rng.uniform(0, math.tau)))
        # Every added obstacle has a static-wall clearance along its vertical patrol.
        # The short routes also fit through the corridors in the legacy mazes.
        for lane in rng.sample([(x + 0.5, y + 0.5) for x in range(1, self.width - 1)
                                for y in range(1, self.height - 1)],
                               (self.width - 2) * (self.height - 2)):
            if len(patrols) == count:
                break
            x, y = lane
            if (self.wall_collision(x, y, 0.36, vertical_travel=0.39)
                    or math.dist(lane, self.fixed_start) < 1.2
                    or any(math.dist(lane, patrol[:2]) < 1.6 for patrol in patrols)):
                continue
            patrols.append((x, y, 0.39, rng.uniform(0.7, 1.5), rng.uniform(0, math.tau)))
        return patrols

    def obstacles(self, tick=None):
        tick = self.steps if tick is None else tick
        return [(x, y + amplitude * math.sin(tick * DT * rate + phase), 0.36)
                for x, y, amplitude, rate, phase in self.patrols]

    def wall_collision(self, x, y, radius, vertical_travel=0):
        for ix in range(math.floor(x - radius), math.floor(x + radius) + 1):
            low_cell = math.floor(y - radius - vertical_travel)
            high_cell = math.floor(y + radius + vertical_travel)
            for iy in range(low_cell, high_cell + 1):
                for left, low, right, high in self.buckets.get((ix, iy), ()):
                    dx = max(left - x, 0, x - right)
                    dy = max(low - y - vertical_travel, 0, y - vertical_travel - high)
                    if dx * dx + dy * dy <= radius * radius:
                        return True
        return False

    def collision(self, x, y, tick):
        return self.wall_collision(x, y, RADIUS) or any(
            math.hypot(x - ox, y - oy) <= RADIUS + radius
            for ox, oy, radius in self.obstacles(tick))

    def scan(self):
        rays = []
        obstacles = self.obstacles()
        for index in range(BEAMS):
            angle = self.heading + index * math.tau / BEAMS
            dx, dy = math.cos(angle), math.sin(angle)
            limit = LIDAR_RANGE
            hit_object = False
            for ox, oy, radius in obstacles:
                vx, vy = ox - self.x, oy - self.y
                projection = vx * dx + vy * dy
                discriminant = radius**2 - (vx * dy - vy * dx)**2
                if projection > 0 and discriminant >= 0:
                    hit = max(0, projection - math.sqrt(discriminant))
                    if hit < limit:
                        limit, hit_object = hit, True
            ix, iy = cell_at(self.x, self.y)
            sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
            tx = ((ix + (dx > 0)) - self.x) / dx if dx else math.inf
            ty = ((iy + (dy > 0)) - self.y) / dy if dy else math.inf
            ddx = abs(1 / dx) if dx else math.inf
            ddy = abs(1 / dy) if dy else math.inf
            free = []
            while True:
                for wall in self.buckets.get((ix, iy), ()):
                    hit = ray_box(self.x, self.y, dx, dy, wall)
                    if hit < limit:
                        limit, hit_object = hit, True
                free.append((ix, iy))
                if min(tx, ty) >= limit:
                    break
                if tx < ty:
                    ix += sx
                    tx += ddx
                else:
                    iy += sy
                    ty += ddy
            end = self.x + dx * limit, self.y + dy * limit
            blocked = cell_at(end[0] + dx * 1e-8, end[1] + dy * 1e-8) if hit_object else None
            rays.append((limit, end, free, blocked))
        return rays

    def step(self, left, right, precise=False):
        if self.outcome:
            return 0.0
        targets = tuple(min(1.0, max(-1.0, float(command))) * self.max_speed
                        for command in (left, right))
        previous = math.dist((self.x, self.y), self.goal)
        self.steps += 1
        self.travel = []
        for substep in range(4):
            dt = DT / 4
            if precise or self.wheel_acceleration is None:
                self.wheel_speeds = targets
            else:
                change = self.wheel_acceleration * dt
                self.wheel_speeds = tuple(
                    actual + min(change, max(-change, target - actual))
                    for actual, target in zip(self.wheel_speeds, targets)
                )
            a, b = self.wheel_speeds
            speed, turn = (a + b) / 2, (b - a) / 0.56
            angle = self.heading + turn * dt / 2
            half_turn = turn * dt / 2
            travel = speed * dt if not half_turn else speed * dt * math.sin(half_turn) / half_turn
            x = self.x + travel * math.cos(angle)
            y = self.y + travel * math.sin(angle)
            if self.collision(x, y, self.steps - 1 + (substep + 1) / 4):
                self.outcome = "collision"
                break
            self.x, self.y = x, y
            self.heading = math.remainder(self.heading + turn * dt, math.tau)
            self.travel.append((x, y))
        distance = math.dist((self.x, self.y), self.goal)
        if self.outcome is None:
            if distance <= 0.29:
                self.outcome = "goal"
            elif self.steps >= self.max_steps:
                self.outcome = "timeout"
        if precise or self.outcome:
            self.wheel_speeds = (0.0, 0.0)
        self.trajectory.extend(self.travel)
        self.lidar = self.scan()
        terminal = {"collision": self.rewards.collision, "goal": self.rewards.goal}
        return self.rewards.step + self.rewards.shaping * (previous - distance) + terminal.get(self.outcome, 0)
