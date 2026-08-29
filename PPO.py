"""
Deterministic inference policy for the PPO submission.

Loads a stable-baselines3 PPO model trained on the environment's native
MultiDiscrete([11, 11, 11]) action space (see train_ppo.py) and performs
inference only, per the policy-submission interface: no env.step() /
env.reset() calls, no access to anything beyond the documented observation,
and deterministic action selection.
"""
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO as PPOAlgorithm

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "ppo_inventory.zip"

if MODEL_PATH.exists():
    PPO_MODEL = PPOAlgorithm.load(MODEL_PATH, device="cpu")
else:
    PPO_MODEL = None
    import warnings
    warnings.warn(
        f"Model file {MODEL_PATH} not found. run_policy will return all-zero "
        f"orders until train_ppo.py has been run."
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
    PPO deterministic inference policy.
    Returns actual order quantities.
    """

    if PPO_MODEL is None:
        return [0, 0, 0]

    action_indices, _ = PPO_MODEL.predict(observation, deterministic=True)
    action_indices = np.asarray(action_indices).reshape(-1)

    quantities = ACTION_VALUES[action_indices]
    return quantities.astype(int).tolist()
