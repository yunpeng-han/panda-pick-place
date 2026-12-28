"""Whole task on development scenes, including failures that must be noticed."""

import numpy as np
import pytest

from panda_pp.robot import RobotModel
from panda_pp.scene import build_model
from panda_pp.sim import Simulation
from panda_pp.task import PickPlaceTask


@pytest.fixture
def task(model, robot, cfg, scene):
    return PickPlaceTask(Simulation(model, robot, cfg), robot, scene, cfg)


def inject(task, state, action):
    """Run `action` right after the handler of `state`."""
    handler = task.handlers[state]

    def wrapped():
        following = handler()
        action()
        return following

    task.handlers[state] = wrapped


def test_success(task):
    res = task.run()
    assert res.success, res.reason
    assert res.metrics["place_error_mm"] < 5


def test_missing_object_is_reported_as_empty_grasp(task):
    def remove():
        adr = task.sim.model.joint("object_free").qposadr[0]
        task.sim.data.qpos[adr:adr + 2] += [0.0, 0.5]

    inject(task, "PREGRASP", remove)
    res = task.run()
    assert not res.success and res.failed_in == "CLOSE" and "empty" in res.reason


def test_drop_during_transport_is_reported(task):
    # Weak grip from the lift on: the object slips out.
    inject(task, "LIFT", lambda: setattr(task.sim, "grip_force", 5.0))
    res = task.run()
    assert not res.success and res.failed_in == "TRANSPORT" and "lost" in res.reason


def test_contact_with_the_table_fails_the_run(task):
    """The verdict must not ignore contacts, even if the object is placed correctly."""
    def press():
        q = task.sim.q_des.copy()
        low = task.plans["APPROACH"].q[-1].copy()
        low[1] += 0.06  # shoulder forward: pushes the fingertips into the table
        for u in np.linspace(0, 1, 500):
            task.sim.step(q + u * (low - q), np.zeros(7), np.zeros(7), "APPROACH", ())
        task.sim.step(q, np.zeros(7), np.zeros(7), "APPROACH", ())

    inject(task, "APPROACH", press)
    res = task.run()
    assert not res.success and "unexpected contact" in res.reason and "table" in res.reason


# --- stage 2: obstacles, grasp candidates, retries ---


@pytest.fixture
def cluttered_task(cluttered, cfg):
    model = build_model(cluttered, cfg)
    robot = RobotModel(model, cfg)
    return PickPlaceTask(Simulation(model, robot, cfg), robot, cluttered, cfg, stage=2)


def shift_object(task, dy):
    adr = task.sim.object_qadr
    task.sim.data.qpos[adr + 1] += dy


def test_cluttered_scene_keeps_its_distance(cluttered_task, cfg):
    res = cluttered_task.run()
    assert res.success and not res.attempts, res.reason
    planned = cfg["collision"]["d_safe"] * 1e3
    assert res.metrics["min_clearance_mm"] > planned - res.metrics["max_arm_deviation_free_mm"] - 0.5


def test_retry_reads_the_new_pose_and_uses_another_grasp(cluttered_task):
    """The object is moved away once, just before the gripper closes on it."""
    moved = []

    def move_once():
        if not moved:
            moved.append(cluttered_task.grasp.name)
            shift_object(cluttered_task, 0.12)

    inject(cluttered_task, "PREGRASP", move_once)
    res = cluttered_task.run()
    assert res.success, res.reason
    assert len(res.attempts) == 1 and res.attempts[0][0] == "CLOSE" and "empty" in res.attempts[0][1]
    assert res.metrics["attempts"] == 2 and res.metrics["grasp"] != moved[0]


def test_gives_up_after_three_retries(cluttered_task):
    side = [0.12]

    def always_move():
        shift_object(cluttered_task, side[0])
        side[0] = -side[0]

    inject(cluttered_task, "PREGRASP", always_move)
    res = cluttered_task.run()
    assert not res.success and len(res.attempts) == 4 and res.failed_in == "CLOSE"
