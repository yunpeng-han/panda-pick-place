"""Simulation loop: runs trajectories under control, logs every step, watches contacts."""

import mujoco
import numpy as np

from .collision import ContactClassifier
from .control import Gripper, JointController



def _box_corners(x, y, z):
    return np.array([[a, b, c] for a in (-x, x) for b in (-y, y) for c in z])


# Boxes in the TCP frame (z points away from the hand, y is the finger axis) that enclose the
# hand, and the fingers with any object the scenes contain.
HAND_BOX = np.vstack([_box_corners(0.035, 0.105, (-0.11, -0.045)),
                      _box_corners(0.045, 0.045, (-0.045, 0.07))])


class VideoRecorder:
    """Offscreen frames at a fixed rate, with the scene and phase written on them."""

    def __init__(self, model, path_writer, fps=30, size=(720, 1280), label=""):
        from PIL import ImageFont
        self.renderer = mujoco.Renderer(model, *size)
        self.writer, self.period, self.label = path_writer, 1.0 / fps, label
        self.next_time = 0.0
        self.font = ImageFont.load_default(26)

    def update(self, data, phase):
        if data.time < self.next_time:
            return
        from PIL import Image, ImageDraw
        self.next_time += self.period
        self.renderer.update_scene(data, camera="demo")
        frame = Image.fromarray(self.renderer.render())
        ImageDraw.Draw(frame).text((28, 24), f"{self.label}  {phase}", font=self.font,
                                   fill=(25, 25, 25))
        self.writer.append_data(np.asarray(frame))

    def close(self):
        self.renderer.close()


class Simulation:
    def __init__(self, model, robot, cfg, recorder=None):
        self.model, self.data = model, mujoco.MjData(model)
        self.robot, self.cfg, self.recorder = robot, cfg, recorder
        self.controller, self.gripper = JointController(robot, cfg), Gripper(cfg)
        self.classifier = ContactClassifier(model)
        self.link_ids = [model.body(f"link{i}").id for i in range(1, 8)]
        self.object = model.body("object").id
        self.object_qadr = model.joint("object_free").qposadr[0]
        self.object_dadr = model.joint("object_free").dofadr[0]
        self.dt = model.opt.timestep
        self.M = np.zeros((model.nv, model.nv))

        self.q_des = robot.home_q.copy()  # last commanded configuration
        self.grip_force = self.gripper.open
        self.unexpected = {}              # (phase, body pair) -> first time of contact
        self.log = {k: [] for k in ("t", "q", "q_des", "qd", "tau", "width", "fingers", "object", "phase")}

        self.data.qpos[robot.qadr] = robot.home_q
        self.data.qpos[robot.finger_qadr] = cfg["gripper"]["max_width"] / 2
        mujoco.mj_forward(model, self.data)

    # --- state read from the simulation (perception is assumed to be solved) ---

    @property
    def width(self):
        return float(self.data.qpos[self.robot.finger_qadr].sum())

    def object_pose(self):
        return self.data.xpos[self.object].copy(), self.data.xmat[self.object].reshape(3, 3).copy()

    def object_speed(self):
        return float(np.linalg.norm(self.data.qvel[self.object_dadr:self.object_dadr + 3]))

    def object_in_tcp(self):
        p, _ = self.object_pose()
        tcp = self.data.site_xpos[self.robot.tcp]
        return self.data.site_xmat[self.robot.tcp].reshape(3, 3).T @ (p - tcp)

    # --- motion ---

    def step(self, q_des, qd_des, qdd_des, phase, allowed):
        """One control period: read the state, compute the torque, integrate."""
        m, d, r = self.model, self.data, self.robot
        mujoco.mj_step1(m, d)  # kinematics, contacts, M and qfrc_bias at the current state
        q, qd = d.qpos[r.qadr].copy(), d.qvel[r.dadr].copy()
        mujoco.mj_fullM(m, d, self.M)
        tau = self.controller.torque(q, qd, q_des, qd_des, qdd_des,
                                     self.M[np.ix_(r.dadr, r.dadr)], d.qfrc_bias[r.dadr])
        d.ctrl[:7], d.ctrl[7] = tau, self.grip_force

        for pair in self.classifier.violations(d, allowed):
            self.unexpected.setdefault((phase, pair), round(d.time, 3))
        for key, value in (("t", d.time), ("q", q), ("q_des", q_des.copy()), ("qd", qd),
                           ("tau", tau), ("width", self.width), ("phase", phase),
                           ("fingers", d.qpos[r.finger_qadr].copy()),
                           ("object", d.qpos[self.object_qadr:self.object_qadr + 7].copy())):
            self.log[key].append(value)
        if self.recorder:
            self.recorder.update(d, phase)
        mujoco.mj_step2(m, d)
        self.q_des = q_des

    def follow(self, traj, phase, allowed):
        for q, qd, qdd in zip(traj.q, traj.qd, traj.qdd):
            self.step(q, qd, qdd, phase, allowed)

    def hold(self, duration, phase, allowed):
        q, zero = self.q_des.copy(), np.zeros(7)
        for _ in range(int(round(duration / self.dt))):
            self.step(q, zero, zero, phase, allowed)

    def close_gripper(self, phase, allowed):
        """Close with constant force until the fingers have stopped for 0.1 s."""
        self.grip_force = self.gripper.close
        still = 0.0
        for _ in range(int(self.cfg["gripper"]["close_timeout"] / self.dt)):
            self.hold(self.dt, phase, allowed)
            moving = np.abs(self.data.qvel[self.robot.finger_dadr]).max() > 1e-3
            still = 0.0 if moving else still + self.dt
            if still > 0.1:
                break

    def open_gripper(self, phase, allowed):
        self.grip_force = self.gripper.open
        self.hold(self.cfg["gripper"]["open_time"], phase, allowed)

    def tracking(self, arm_period=0.005):
        """Logged arrays plus joint error (rad) and TCP position error (m) at every step,
        and the deviation of the whole arm (m) every arm_period seconds."""
        out = {k: np.array(v) for k, v in self.log.items()}
        out["q_err"] = out["q_des"] - out["q"]
        fk = self.robot.fk
        out["tcp_err"] = np.array([np.linalg.norm(fk(a)[0] - fk(b)[0])
                                   for a, b in zip(out["q_des"], out["q"])])
        every = max(1, int(round(arm_period / self.dt)))
        out["arm_dev"] = np.array([
            np.linalg.norm(self._arm_points(a) - self._arm_points(b), axis=1).max()
            for a, b in zip(out["q_des"][::every], out["q"][::every])])
        out["arm_dev_phase"] = out["phase"][::every]
        return out

    def _arm_points(self, q):
        """Points that bound how far the arm is from where it was planned to be: all link
        frames, and the corners of boxes around the hand, the fingers and the object."""
        p, R = self.robot.fk(q)
        links = self.robot.data.xpos[self.link_ids]
        return np.vstack([links, p + HAND_BOX @ R.T])
