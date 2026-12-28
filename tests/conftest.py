import mujoco
import numpy as np
import pytest

from panda_pp import load_config
from panda_pp.collision import CollisionChecker
from panda_pp.robot import RobotModel
from panda_pp.scene import build_model, sample_scene

DEV_SEED = 900  # development seed, not one of the evaluation seeds


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def scene(cfg):
    return sample_scene(cfg, DEV_SEED)


@pytest.fixture(scope="session")
def model(scene, cfg) -> mujoco.MjModel:
    return build_model(scene, cfg)


@pytest.fixture
def robot(model, cfg):
    return RobotModel(model, cfg)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def checker(robot, scene, cfg):
    """Planner's checker for the scene without obstacles."""
    return CollisionChecker(build_model(scene, cfg, cfg["collision"]["model_margin"]), robot, cfg)


@pytest.fixture(scope="session")
def cluttered(cfg):
    return sample_scene(cfg, DEV_SEED, stage=2)


@pytest.fixture
def cluttered_checker(cluttered, robot, cfg):
    c = CollisionChecker(build_model(cluttered, cfg, cfg["collision"]["model_margin"]), robot, cfg)
    c.set_object_pose(cluttered.object_pos, cluttered.object_R)
    return c
