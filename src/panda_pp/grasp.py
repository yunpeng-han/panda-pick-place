"""Grasp candidates for a standing box, picked from above.

A parallel gripper holds a box safely only if the fingers press on two opposite faces. That
leaves four angles about the vertical axis: 0 and 180 degrees close across one pair of faces,
90 and 270 across the other. The two angles of a pair differ in the pose of the arm (joint 7
turns by 180 degrees), which matters near obstacles and joint limits. Each angle comes with
two grasp heights, which makes eight candidates.
"""

from dataclasses import dataclass

import numpy as np

from .robot import rot_z

# TCP orientation with z pointing down and the finger axis (TCP y) along -y of the object.
TOP_DOWN = np.diag([1.0, -1.0, -1.0])


@dataclass
class Grasp:
    name: str
    p_rel: np.ndarray  # TCP position in the object frame
    R_rel: np.ndarray  # TCP rotation in the object frame
    width: float       # object width between the fingers

    def tcp_pose(self, object_pos, object_R):
        return object_pos + object_R @ self.p_rel, object_R @ self.R_rel

    def object_in_tcp(self):
        return -self.R_rel.T @ self.p_rel, self.R_rel.T


def top_grasp(size, quarter_turns=0, tcp_height=None, name="centre") -> Grasp:
    """Grasp from above with the TCP on the vertical axis of the box, tcp_height above its
    bottom (default: at its centre)."""
    z = 0.0 if tcp_height is None else tcp_height - size[2] / 2
    width = size[1] if quarter_turns % 2 == 0 else size[0]
    return Grasp(name, np.array([0.0, 0.0, z]), rot_z(quarter_turns * np.pi / 2) @ TOP_DOWN,
                 float(width))


def grasp_candidates(size, cfg):
    c = cfg["grasp"]
    low = max(size[2] - c["palm_depth"], c["min_tcp_height"])
    high = max(size[2] - c["top_offset"], c["min_tcp_height"])
    return [top_grasp(size, k, h, f"{90 * k} deg {label}")
            for k in range(4) for h, label in ((low, "low"), (high, "high"))]


def fits_gripper(grasp: Grasp, cfg) -> bool:
    c = cfg["gripper"]
    return grasp.width <= c["max_width"] - c["clearance"]
