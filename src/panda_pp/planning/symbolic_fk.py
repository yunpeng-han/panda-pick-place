"""Forward kinematics of the arm as CasADi expressions, for the trajectory optimiser.

The constant transforms between the links are read from the MuJoCo model, so there is one
source for the geometry. tests/test_trajopt.py compares the result with MuJoCo."""

import casadi as ca
import mujoco
import numpy as np


def _rotation(quat):
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, quat)
    return R.reshape(3, 3)


def link_poses(model, q):
    """Positions and rotation matrices of link1 ... link7 in the world, functions of q.

    Each step is the fixed offset of the link in its parent followed by a rotation by the
    joint angle about the local z axis:  T_i = T_{i-1} Trans(p_i) R_i Rz(q_i)."""
    p, R, poses = ca.SX.zeros(3), ca.SX.eye(3), []
    for i in range(7):
        body = model.body(f"link{i + 1}").id
        p = p + R @ ca.DM(model.body_pos[body])
        c, s = ca.cos(q[i]), ca.sin(q[i])
        Rz = ca.vertcat(ca.horzcat(c, -s, 0), ca.horzcat(s, c, 0), ca.horzcat(0, 0, 1))
        R = R @ ca.sparsify(ca.DM(_rotation(model.body_quat[body])), 1e-9) @ Rz
        poses.append((p, R))
    return poses


def fixed_in_link7(model, body, points, finger_q=0.0):
    """Points given in the frame of the hand, a finger or the TCP, expressed in link 7."""
    hand = model.body("hand").id
    p, R = model.body_pos[hand], _rotation(model.body_quat[hand])
    if body == "tcp":
        site = model.site("tcp").id
        p, R = p + R @ model.site_pos[site], R @ _rotation(model.site_quat[site])
    elif body != "hand":
        b = model.body(body).id
        Rb = _rotation(model.body_quat[b])
        slide = Rb @ np.array([0.0, finger_q, 0.0])  # the finger joints slide along local y
        p, R = p + R @ (model.body_pos[b] + slide), R @ Rb
    return p + np.asarray(points) @ R.T
