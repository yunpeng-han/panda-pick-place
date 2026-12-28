"""Motion planners. All of them return a PlanResult."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trajectory:
    t: np.ndarray    # (N,)
    q: np.ndarray    # (N, 7)
    qd: np.ndarray   # (N, 7)
    qdd: np.ndarray  # (N, 7)

    @property
    def duration(self):
        return float(self.t[-1])


@dataclass
class PlanResult:
    success: bool
    trajectory: Trajectory | None = None
    planning_time: float = 0.0
    reason: str = ""
    info: dict = field(default_factory=dict)
