"""Online occupancy mapping, frontier extraction and path following."""

from collections import Counter, deque
from heapq import heappop, heappush
import math

from .sim import cell_at, center, neighbors

SLOTS = 8
FEATURES = 6


def astar(start, goal, free):
    if goal not in free:
        return []
    queue = [(0, 0, start)]
    costs = {start: 0}
    parents = {}
    while queue:
        _, cost, cell = heappop(queue)
        if cell == goal:
            path = [cell]
            while cell in parents:
                cell = parents[cell]
                path.append(cell)
            return path[::-1]
        if cost != costs[cell]:
            continue
        for other in neighbors(cell):
            if other in free and cost + 1 < costs.get(other, math.inf):
                costs[other] = cost + 1
                parents[other] = cell
                estimate = abs(other[0] - goal[0]) + abs(other[1] - goal[1])
                heappush(queue, (cost + 1 + estimate, cost + 1, other))
    return []


class Navigation:
    def __init__(self, sim):
        self.sim = sim
        self.free = set()
        self.blocked = set()
        self.visits = Counter()
        self.path = []
        self.target = None
        self.candidates = []
        self.direct = []
        self.observe()

    @property
    def cell(self):
        return cell_at(self.sim.x, self.sim.y)

    def observe(self):
        seen_free = set()
        hits = set()
        for _, _, free, hit in self.sim.lidar:
            seen_free.update(free)
            if hit is not None:
                hits.add(hit)
        hits.discard(self.cell)
        self.blocked.difference_update(seen_free - hits)
        self.blocked.update(hits)
        self.free.update(seen_free)
        self.free.difference_update(hits)
        self.free.add(self.cell)

    def options(self):
        start = self.cell
        goal = cell_at(*self.sim.goal)
        self.direct = astar(start, goal, self.free)
        if self.direct:
            self.candidates = []
            return [0.0] * (SLOTS * FEATURES) + [1.0]
        queue = deque([start])
        distances = {start: 0}
        candidates = []
        while queue:
            cell = queue.popleft()
            adjacent = neighbors(cell)
            for other in adjacent:
                if other in self.free and other not in distances:
                    distances[other] = distances[cell] + 1
                    queue.append(other)
            unknown = sum(other not in self.free and other not in self.blocked for other in adjacent)
            if unknown and cell != start:
                goal_distance = math.dist(cell, goal)
                distance = distances[cell]
                visits = self.visits[cell]
                score = goal_distance + 0.35 * distance + 5 * visits - 0.65 * unknown
                candidates.append((score, cell, distance, goal_distance, unknown, visits))
        self.candidates = sorted(candidates)[:SLOTS]
        features = [[1.0, min(distance / 30, 1), min(goal_distance / 30, 1), unknown / 4,
                     min(visits, 6) / 6, max(-1, min(score / 40, 1))]
                    for score, _, distance, goal_distance, unknown, visits in self.candidates]
        features += [[0.0] * FEATURES for _ in range(SLOTS - len(features))]
        return [v for row in features for v in row] + [0.0]

    def select(self, index):
        if self.direct:
            self.path = self.direct.copy()
            self.target = self.path[-1]
        elif self.candidates:
            self.target = self.candidates[index % len(self.candidates)][1]
            self.visits[self.target] += 1
            self.path = astar(self.cell, self.target, self.free)
        else:
            self.path = []
            self.target = None

    def waypoint(self, cell):
        goal = cell_at(*self.sim.goal)
        return self.sim.goal if self.target == goal and cell == goal else center(cell)

    def wheels(self):
        sim = self.sim
        while self.path:
            x, y = self.waypoint(self.path[0])
            distance = math.hypot(x - sim.x, y - sim.y)
            tolerance = 0.28 if len(self.path) > 1 else 0.035
            if distance > tolerance:
                break
            self.path.pop(0)
        if not self.path:
            return 0.0, 0.0
        angle = math.remainder(math.atan2(y - sim.y, x - sim.x) - sim.heading, math.tau)
        turn = max(-0.65, min(0.65, angle * 1.10))
        speed = min(0.86, distance / 0.2) * max(0.0, math.cos(angle)) ** 2
        scale = max(1.0, speed + abs(turn))
        return (speed - turn) / scale, (speed + turn) / scale

    def tick(self, wheels=None, precise=False):
        reward = self.sim.step(*(self.wheels() if wheels is None else wheels), precise=precise)
        self.observe()
        return reward

    def needs_choice(self):
        if not self.path:
            return True
        if self.target != cell_at(*self.sim.goal) and astar(
            self.cell, cell_at(*self.sim.goal), self.free
        ):
            return True
        return any(cell not in self.free for cell in self.path)
