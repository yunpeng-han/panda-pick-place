"""RRT-Connect (Kuffner and LaValle, 2000) in joint space.

Two trees grow from the start and the goal. In every iteration one tree takes a single step
towards a random configuration (extend). The other tree then walks towards the new node until
it arrives or is blocked (connect). Arriving joins the trees and gives a path. The roles swap
after each iteration.

Why this planner: the collision-free set of a 7-DOF arm has no explicit description, only a
yes/no test per configuration. RRT-Connect needs nothing else, explores high dimensions
quickly, and the greedy connect step makes the common, mostly open scenes very fast. It is
probabilistically complete but not optimal, hence the shortcut step afterwards.
"""

import time

import numpy as np


class Tree:
    def __init__(self, root, capacity=1024):
        self.nodes = np.empty((capacity, len(root)))
        self.nodes[0] = root
        self.parent = [-1]

    def add(self, q, parent):
        if len(self.parent) == len(self.nodes):
            self.nodes = np.vstack([self.nodes, np.empty_like(self.nodes)])
        self.nodes[len(self.parent)] = q
        self.parent.append(parent)
        return len(self.parent) - 1

    def nearest(self, q):
        d = self.nodes[:len(self.parent)] - q
        return int(np.einsum("ij,ij->i", d, d).argmin())

    def path_to_root(self, i):
        path = []
        while i >= 0:
            path.append(self.nodes[i])
            i = self.parent[i]
        return path


def rrt_connect(q_start, q_goal, is_free, edge_free, q_min, q_max, rng, cfg):
    """Returns (path, info). path is an array of waypoints, or None with info["reason"].

    The iteration limit is what normally ends a hopeless search, because it gives the same
    result on every machine. The wall-clock limit is only a safety net."""
    c = cfg["rrt"]
    info = {"iterations": 0, "nodes": 2, "reason": "", "direct": False, "hit_time_limit": False}
    q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
    for q, name in ((q_start, "start"), (q_goal, "goal")):
        if not is_free(q):
            info["reason"] = f"{name} configuration too close to a collision"
            return None, info
    if edge_free(q_start, q_goal):
        info["direct"] = True
        return np.array([q_start, q_goal]), info

    def step(tree, q_target):
        """One step from the nearest node. Returns (node index or None, reached target)."""
        near = tree.nearest(q_target)
        q_near = tree.nodes[near]
        delta = q_target - q_near
        dist = np.linalg.norm(delta)
        reached = dist <= c["step"]
        q_new = q_target if reached else q_near + delta * (c["step"] / dist)
        if not edge_free(q_near, q_new):
            return None, False
        return tree.add(q_new, near), reached

    deadline = time.perf_counter() + c["time_limit"]
    start_tree, goal_tree = Tree(q_start), Tree(q_goal)
    a, b = start_tree, goal_tree
    for it in range(1, c["max_iters"] + 1):
        info["iterations"] = it
        new, _ = step(a, rng.uniform(q_min, q_max))
        if new is not None:
            target, reached = a.nodes[new].copy(), False
            other = 0
            while other is not None and not reached:
                other, reached = step(b, target)
            if reached:
                i, j = (new, other) if a is start_tree else (other, new)
                path = start_tree.path_to_root(i)[::-1] + goal_tree.path_to_root(j)[1:]
                info["nodes"] = len(a.parent) + len(b.parent)
                return np.array(path), info
        a, b = b, a
        if time.perf_counter() > deadline:
            info["hit_time_limit"] = True
            break
    info["nodes"] = len(a.parent) + len(b.parent)
    info["reason"] = ("time limit" if info["hit_time_limit"] else "iteration limit") + " reached"
    return None, info
