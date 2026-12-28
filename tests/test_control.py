import copy

import mujoco
import numpy as np
import pytest

from panda_pp.collision import OBJECT_TABLE
from panda_pp.control import JointController
from panda_pp.planning.time_param import LinePath, parametrize
from panda_pp.sim import Simulation


@pytest.mark.parametrize("offset", [np.zeros(7), [0.5, 0.6, -0.3, 0.4, 0.5, 0.3, -0.5]])
def test_static_hold_has_small_steady_state_error(model, robot, cfg, offset):
    q = robot.home_q + offset
    sim = Simulation(model, robot, cfg)
    sim.data.qpos[robot.qadr] = q
    sim.q_des = q.copy()
    sim.hold(2.0, "HOLD", ())
    assert np.abs(sim.data.qpos[robot.qadr] - q).max() < 1e-4
    assert np.abs(sim.data.qvel[robot.dadr]).max() < 1e-4


def test_torque_is_clipped(robot, cfg):
    controller = JointController(robot, cfg)
    q = robot.home_q
    tau = controller.torque(q, np.zeros(7), q + 1.0, np.zeros(7), np.zeros(7), np.eye(7), np.zeros(7))
    np.testing.assert_allclose(tau, [87, 87, 87, 87, 12, 12, 12])


def test_feedforward_tracks_fast_motion_with_low_gains(model, robot, cfg):
    """At the acceleration limit, with a third of the normal gains: the feedforward has to do
    the work. The object stays on the table."""
    errors = {}
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    goal = robot.home_q + [0.12, 0.2, 0.12, 0.15, 0.1, 0.1, 0.1]
    traj = parametrize(LinePath(robot.home_q, goal), v, a, model.opt.timestep)
    assert (np.abs(traj.qdd) / a).max() > 0.95
    for feedforward in (True, False):
        c = copy.deepcopy(cfg)
        c["control"].update(feedforward=feedforward, kp=[600, 600, 600, 600, 250, 150, 50])
        sim = Simulation(model, robot, c)
        sim.follow(traj, "MOVE", {OBJECT_TABLE})
        errors[feedforward] = sim.tracking()["arm_dev"].max()
    assert errors[True] < 1e-3
    assert errors[False] > 5 * errors[True]


def test_gripper_applies_the_configured_force(model, robot, cfg, scene):
    """Squeeze the object at the TCP and read the contact normal force on each finger."""
    sim = Simulation(model, robot, cfg)
    d = sim.data
    adr = model.joint("object_free").qposadr[0]
    d.qpos[adr:adr + 3], R = robot.fk(robot.home_q)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    d.qpos[adr + 3:adr + 7] = quat
    d.qpos[robot.finger_qadr] = scene.size[1] / 2  # already closed, or the object falls out
    sim.close_gripper("CLOSE", ())
    force, wrench = {"left_finger": 0.0, "right_finger": 0.0}, np.empty(6)
    for i, geoms in enumerate(d.contact.geom):
        bodies = [model.body(model.geom_bodyid[g]).name for g in geoms]
        finger = next(b for b in bodies if b in force)
        mujoco.mj_contactForce(model, d, i, wrench)
        force[finger] += wrench[0]
    for f in force.values():
        assert f == pytest.approx(cfg["gripper"]["grasp_force"], rel=0.05)
    assert sim.width == pytest.approx(scene.size[1], abs=1e-3)
