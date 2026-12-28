"""Joint-space tracking control and the gripper force command."""

import numpy as np


class JointController:
    """PD control with acceleration feedforward and gravity compensation:

        tau = M(q) qdd_d + D qd_d + Kp (q_d - q) + Kd (qd_d - qd) + qfrc_bias

    M(q) is the joint-space inertia matrix, so M(q) qdd_d is the torque the planned
    acceleration needs. qfrc_bias is C(q, qd) qd + g(q): gravity plus the Coriolis and
    centrifugal terms. D is the passive viscous damping of the joints. With a perfect model
    these terms alone produce the planned motion, and the PD part only corrects what the
    model misses. Without the feedforward the PD part has to generate M(q) qdd_d itself,
    which takes a position error of about M qdd_d / Kp.

    The weight and inertia of a grasped object are not compensated.

    model_scale multiplies M and qfrc_bias and is 1 in normal operation. The stress test
    sets it to 0.9 and 1.1 to imitate an inaccurate model.
    """

    def __init__(self, robot, cfg):
        c = cfg["control"]
        self.kp, self.kd = np.array(c["kp"]), np.array(c["kd"])
        self.feedforward = c["feedforward"]
        self.damping = robot.damping if c["damping_compensation"] else np.zeros(7)
        self.model_scale = c["model_scale"]
        self.tau_max = robot.tau_max

    def torque(self, q, qd, q_des, qd_des, qdd_des, M, bias):
        tau = self.kp * (q_des - q) + self.kd * (qd_des - qd) + self.model_scale * bias
        if self.feedforward:
            tau += self.model_scale * (M @ qdd_des) + self.damping * qd_des
        return np.clip(tau, -self.tau_max, self.tau_max)


class Gripper:
    """Constant force per finger: the actuator command is a force in N, closing is negative."""

    def __init__(self, cfg):
        self.cfg = cfg["gripper"]
        self.open = self.cfg["open_force"]
        self.close = -self.cfg["grasp_force"]

    def grasp_state(self, width, object_width):
        """'held', 'empty' or 'misaligned', judged only from the settled finger width."""
        if abs(width - object_width) <= self.cfg["held_tol"]:
            return "held"
        return "empty" if width <= self.cfg["empty_width"] else "misaligned"
