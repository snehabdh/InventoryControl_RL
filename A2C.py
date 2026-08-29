"""
Deterministic inference policy for the A2C submission.

Loads a stable-baselines3 A2C model trained on the environment's native
MultiDiscrete([11, 11, 11]) action space (see train_a2c.py) and performs
inference only, per the policy-submission interface.
"""
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C as A2CAlgorithm

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "a2c_inventory.zip"

if MODEL_PATH.exists():
    A2C_MODEL = A2CAlgorithm.load(MODEL_PATH, device="cpu")
else:
    A2C_MODEL = None
    import warnings
    warnings.warn(
        f"Model file {MODEL_PATH} not found. run_policy will return all-zero "
        f"orders until train_a2c.py has been run."
    )


def run_policy(observation):
    """
    Return the order quantities for the three products.

    Input:
        observation: Dictionary containing the current environment observation.

    Output:
        A list of three order quantities.
        Each quantity must be one of:
        0, 10, 20, ..., 100
    """

    """
    A2C deterministic inference policy.
    Returns actual order quantities.
    """

    if A2C_MODEL is None:
        return [0, 0, 0]

    action_indices, _ = A2C_MODEL.predict(observation, deterministic=True)
    action_indices = np.asarray(action_indices).reshape(-1)

    quantities = ACTION_VALUES[action_indices]
    return quantities.astype(int).tolist()
