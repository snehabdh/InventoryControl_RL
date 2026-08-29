import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACTION_VALUES = np.arange(0, 101, 10, dtype=np.int64)

JOINT_ACTIONS = np.array(
    list(itertools.product(range(11), repeat=3)),
    dtype=np.int64
)

NUM_ACTIONS = len(JOINT_ACTIONS)   # 1331


def preprocess_observation(observation):
    """
    Convert the official dictionary observation into a flat
    numerical state vector with scaled features.

    Observation:
        inventory             : (3,) scaled by 100
        arrival_pipeline      : (3,4) scaled by 100
        demand_history        : (7,3) scaled by 100
        day                   : scalar scaled by 50
        capacity_utilisation  : scalar (0 to 1)
    """

    inventory = np.asarray(
        observation["inventory"], dtype=np.float32
    ) / 100.0

    pipeline = np.asarray(
        observation["arrival_pipeline"], dtype=np.float32
    ) / 100.0

    demand_history = np.asarray(
        observation["demand_history"], dtype=np.float32
    ) / 100.0

    day = np.asarray(
        observation["day"],
        dtype=np.float32
    ).flatten() / 50.0

    capacity = np.asarray(
        observation["capacity_utilisation"],
        dtype=np.float32
    ).flatten()

    state = np.concatenate([
        inventory,
        pipeline.flatten(),
        demand_history.flatten(),
        day,
        capacity,
    ])

    return state.astype(np.float32)


class QNetwork(nn.Module):
    """Same architecture as the DQN / Double DQN networks. This technique is
    distinguished from those two purely by its *training-time* update rule
    (see train_nn_qlearning.py): a single network with no experience replay
    buffer and no separate target network -- online semi-gradient Q-learning,
    the direct neural-network generalisation of tabular Q-learning. Inference
    here is the same argmax over learned Q-values as the other two
    techniques.
    """

    def __init__(self, state_dim=38, num_actions=1331):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, num_actions)
        )

    def forward(self, x):
        return self.network(x)


NNQ_MODEL = QNetwork().to(DEVICE)
MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "nnq_inventory.pt"

if MODEL_PATH.exists():
    NNQ_MODEL.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
else:
    import warnings
    warnings.warn(f"Model file {MODEL_PATH} not found. Running with uninitialized weights.")

NNQ_MODEL.eval()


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
    Neural-network Q-learning deterministic inference policy.
    Returns actual order quantities.
    """

    state = preprocess_observation(observation)

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = NNQ_MODEL(state_tensor)

        action_index = torch.argmax(
            q_values,
            dim=1
        ).item()

    action = JOINT_ACTIONS[action_index]

    quantities = ACTION_VALUES[action]

    return quantities.astype(int).tolist()
