"""Pick and place with a Franka Panda in MuJoCo: planning and control."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path=DEFAULT_CONFIG, overrides=()) -> dict:
    """Read the configuration. overrides: strings like "control.feedforward=false"."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for name in parents:
            node = node[name]
        if last not in node:
            raise KeyError(f"unknown parameter {key}")
        node[last] = yaml.safe_load(value)
    return cfg
