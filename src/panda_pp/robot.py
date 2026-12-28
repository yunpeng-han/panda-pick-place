"""Panda kinematics and limits, computed with MuJoCo.

RobotModel owns a private MjData. Planning queries therefore never touch the state of the
running simulation.
"""

import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]


def rotation_error(R_des, R):
    """Rotation vector (axis * angle, world frame) that turns R into R_des."""
    quat, rotvec = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, (R_des @ R.T).ravel())
    mujoco.mju_quat2Vel(rotvec, quat, 1.0)
    return rotvec


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class RobotModel:
    def __init__(self, model: mujoco.MjModel, cfg: dict):
        self.model = model
        self.data = mujoco.MjData(model)
        joint_ids = [model.joint(n).id for n in ARM_JOINTS]
        finger_ids = [model.joint(n).id for n in FINGER_JOINTS]
        self.qadr = model.jnt_qposadr[joint_ids]
        self.dadr = model.jnt_dofadr[joint_ids]
        self.finger_qadr = model.jnt_qposadr[finger_ids]
        self.finger_dadr = model.jnt_dofadr[finger_ids]
        self.tcp = model.site("tcp").id

        self.q_min, self.q_max = model.jnt_range[joint_ids].T
        self.v_max = np.array(cfg["robot"]["max_velocity"])
        self.a_max = np.array(cfg["robot"]["max_acceleration"])
        self.tau_max = model.actuator_ctrlrange[:7, 1].copy()
        self.damping = model.dof_damping[self.dadr].copy()  # passive joint damping
        self.home_q = np.array(cfg["robot"]["home_q"])

    def fk(self, q):
        """TCP position and rotation matrix in the world frame."""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return (self.data.site_xpos[self.tcp].copy(),
                self.data.site_xmat[self.tcp].reshape(3, 3).copy())

    def jacobian(self, q):
        """6x7 geometric Jacobian of the TCP: [linear; angular] velocity = J qd."""
        self.fk(q)
        mujoco.mj_comPos(self.model, self.data)  # mj_jacSite needs the CoM quantities
        jacp, jacr = np.empty((3, self.model.nv)), np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp)
        return np.vstack([jacp, jacr])[:, self.dadr]

    def within_limits(self, q, margin=0.0):
        q = np.atleast_2d(q)
        return bool(np.all(q >= self.q_min + margin) and np.all(q <= self.q_max - margin))

    def inverse_dynamics(self, q, qd, qdd, payload=0.0, payload_in_tcp=np.zeros(3)):
        """Joint torques for a motion: M qdd + D qd + qfrc_bias, plus a point mass held in the
        gripper, which adds J^T m (a + g) at its position."""
        m, d = self.model, self.data
        d.qpos[self.qadr], d.qvel[:] = q, 0.0
        d.qvel[self.dadr] = qd
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        tau = (M[np.ix_(self.dadr, self.dadr)] @ qdd + self.damping * qd
               + d.qfrc_bias[self.dadr])
        if payload > 0:
            point = (d.site_xpos[self.tcp]
                     + d.site_xmat[self.tcp].reshape(3, 3) @ np.asarray(payload_in_tcp))
            J, Jdot = np.empty((3, m.nv)), np.empty((3, m.nv))
            hand = m.body("hand").id
            mujoco.mj_jac(m, d, J, None, point, hand)
            mujoco.mj_jacDot(m, d, Jdot, None, point, hand)
            J, Jdot = J[:, self.dadr], Jdot[:, self.dadr]
            tau += J.T @ (payload * (J @ qdd + Jdot @ qd - m.opt.gravity))
        return tau
