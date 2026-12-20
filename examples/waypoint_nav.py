"""Independent local waypoint policy for RGB-D navigation."""
import json
import math
import os
import re
from collections import Counter, deque
from heapq import heappop, heappush

import numpy as np


DIR = ((0, 1), (1, 0), (0, -1), (-1, 0))
STEP = 0.25


def project(cell, heading, lateral, depth):
    dx, dz = DIR[heading]
    return (cell[0] * STEP + dx * depth + dz * lateral,
            cell[1] * STEP + dz * depth - dx * lateral)


def distance(cell, point):
    return math.hypot(cell[0] * STEP - point[0], cell[1] * STEP - point[1])


class Strategy:
    requires_depth = True

    def __init__(self):
        self.h = int(os.getenv("V3_H", "3"))
        self.mode = os.getenv("V3_MODE", "adaptive")
        if self.h < 1 or self.mode not in ("adaptive", "dense", "no_map", "cache"):
            raise ValueError("Invalid V3 configuration")

    def reset(self):
        self.cell = (0, 0)
        self.heading = self.step = self.plans = 0
        self.visits = Counter({self.cell: 1})
        self.failed = set()
        self.obstacles = set()
        self.scanned = {}
        self.samples = deque(maxlen=80)
        self.route = deque()
        self.target = self.anchor = self.waypoint = None
        self.support = self.confidence = 0
        self.seen = -100
        self.phase = "SEARCH"
        self.queried = False

    def advance(self, history):
        if not history:
            return
        last = history[-1]
        if last.action == "FORWARD":
            dx, dz = DIR[self.heading]
            nxt = self.cell[0] + dx, self.cell[1] + dz
            if last.feedback.status == "ok":
                self.cell = nxt
                self.visits[nxt] += 1
            else:
                self.failed.add((self.cell, nxt))
                self.route.clear()
        elif last.feedback.status == "ok":
            self.heading = (self.heading + {"LEFT": -1, "RIGHT": 1}[last.action]) % 4
        else:
            self.route.clear()

    def map_depth(self, image, focal):
        if self.mode == "no_map":
            return
        height, width = image.shape
        y, x = np.mgrid[height//2:height:5, 0:width:5]
        z = image[y, x]
        # Project samples between floor level and the top of the agent.
        drop = (y - height / 2) * z / focal
        valid = (z > 0.1) & (z < 4) & (drop > 0.12) & (drop < 1.45)
        coords = project(self.cell, self.heading, (x[valid] - width/2)*z[valid]/focal, z[valid])
        cells = np.rint(np.stack(coords, axis=1)/STEP).astype(int)
        self.obstacles.update(map(tuple, cells.tolist()))
        self.obstacles.difference_update(self.visits)

    def detect(self, obs, client, focal):
        name = re.sub(r"^navigate to the | in the room.*$", "", obs.instruction, flags=re.I)
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
        boxes = json.loads(client.generate(obs.rgb, name))
        self.scanned[self.cell, self.heading] = self.step
        height, width = obs.depth.shape
        for box in boxes:
            if box["score"] < 0.024:
                continue
            l, t, r, b = box["box"]
            x, y = (l+r)/2, (t+b)/2
            w, h = max(1, (r-l)/5), max(1, (b-t)/5)
            patch = obs.depth[max(0,int(y-h)):int(y+h)+1, max(0,int(x-w)):int(x+w)+1]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size:
                z = float(np.median(valid))
                point = project(self.cell, self.heading, (x-width/2)*z/focal, z)
                self.samples.append((point, box["score"], self.cell, self.step))

    def locate(self):
        # Each camera position contributes only its strongest nearby detection.
        recent = [s for s in self.samples if self.step-s[3] <= 15]
        best = 0
        self.target = None
        self.support = self.confidence = 0
        for center, _, _, _ in recent:
            votes = {}
            for point, score, cell, stamp in recent:
                if math.dist(center, point) > 0.48:
                    continue
                weight = score * 0.94**(self.step-stamp)
                if cell not in votes or votes[cell][0] < weight:
                    votes[cell] = weight, point, stamp
            strongest = sorted(votes.values(), reverse=True)[:6]
            total = sum(v[0] for v in strongest)
            # Keep a supported waypoint unless another cluster clearly wins.
            priority = total
            if self.anchor and math.dist(center, self.anchor) < 0.48:
                priority *= 1.35
            if priority > best:
                best = priority
                self.target = tuple(sum(w*p[i] for w,p,_ in strongest)/total for i in range(2))
                self.support = len(votes)
                self.confidence = max(w for w,_,_ in strongest)
                self.seen = max(v[2] for v in votes.values())

    def cost(self, cell):
        if cell in self.obstacles:
            return 6
        return 1.1 if any((cell[0]+x, cell[1]+z) in self.obstacles for x,z in DIR) else 0

    def plan(self):
        # Search in pose space, then commit only the next H actions.
        self.plans += 1
        self.anchor = self.target
        self.route.clear()
        if self.confidence < 0.03 and (self.cell == (0, 0) and
                any((self.cell, d) not in self.scanned for d in range(4))):
            self.phase = "SEARCH"
            self.waypoint = self.cell
            self.route.append(("RIGHT", self.cell))
            return
        self.phase = "EXPLORE" if self.target is None else "APPROACH"
        if self.target and distance(self.cell, self.target) <= 0.86:
            self.phase = "OBSERVE"
        start = self.cell, self.heading
        queue = [(0, start)]
        costs = {start: 0}
        parent = {}
        best = math.inf
        end = None
        while queue:
            g, pose = heappop(queue)
            if g != costs[pose] or g >= best or g > 26:
                continue
            cell, d = pose
            if cell != self.cell:
                if self.target:
                    gap = distance(cell, self.target)
                    penalty = 9*max(0, gap-0.73) + 2*max(0, 0.5-gap)
                else:
                    penalty = 5*self.visits[cell] + 2*(pose in self.scanned)
                if g + penalty < best:
                    best, end = g + penalty, pose
            dx, dz = DIR[d]
            nxt = cell[0]+dx, cell[1]+dz
            moves = [("LEFT", (cell, (d-1)%4), 0.68), ("RIGHT", (cell, (d+1)%4), 0.68)]
            if (cell, nxt) not in self.failed:
                moves.append(("FORWARD", (nxt,d), 1 + self.cost(nxt) + 1.3*self.visits[nxt]))
            for action, dest, price in moves:
                if g + price < costs.get(dest, math.inf):
                    costs[dest] = g + price
                    parent[dest] = pose, action
                    heappush(queue, (g + price, dest))
        path = []
        while end and end != start:
            prev, action = parent[end]
            path.append((action, end[0]))
            end = prev
        self.route.extend(path[::-1][:self.h] or [("RIGHT", self.cell)])
        self.waypoint = self.route[-1][1]

    def act(self, observation, history, model_client):
        if observation.depth is None:
            raise ValueError("V3 requires depth")
        self.step += 1
        self.advance(history)
        focal = observation.depth.shape[0]/(2*math.tan(math.radians(50)))
        self.map_depth(observation.depth, focal)
        view = self.cell, self.heading
        stable = (self.mode != "cache" and self.target and bool(self.route) and self.support >= 2 and
                  distance(self.cell, self.target) > 1.05 and self.step-self.seen <= 2
                  and history and history[-1].action == "FORWARD")
        self.queried = self.mode == "dense" or (self.step - self.scanned.get(view, -100) > 12 and not stable)
        if self.queried:
            self.detect(observation, model_client, focal)
        self.locate()
        if (self.target and self.support >= 2 and self.confidence >= 0.027
                and self.step-self.seen <= 3 and distance(self.cell, self.target) <= 0.86):
            self.phase = "VERIFY"
            self.waypoint = self.cell
            return "STOP"
        changed = ((self.target is None) != (self.anchor is None) or
                   (self.target and math.dist(self.target, self.anchor) > 0.45))
        if not self.route or changed or self.route[0][1] in self.obstacles:
            self.plan()
        return self.route.popleft()[0]

    def diagnostics(self):
        return dict(mode=self.mode, horizon=self.h, phase=self.phase, plans=self.plans,
                    waypoint=self.waypoint, cell=self.cell, target=self.target,
                    support=self.support, confidence=self.confidence, queried=self.queried,
                    estimated_m=distance(self.cell, self.target) if self.target else None)

