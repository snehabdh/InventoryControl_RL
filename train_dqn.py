"""
Train a plain (branching-dueling) Deep Q-Network agent for Industrial
Inventory Control.

Architecture: instead of one 1331-way head over the flattened joint action
space, the network has a shared trunk with a scalar value stream and THREE
independent 11-way advantage streams (one per product / "branch"), combined
with the usual dueling formula. See DQN.py for the network definition and
the reasoning behind it.

Training still uses experience replay and a soft-updated target network,
exactly like train_double_dqn.py. The two scripts differ ONLY in how the
bootstrap target is computed (see the "Optimize Policy Network" block):
plain DQN takes the max over the target network alone per branch, then
averages across branches into a single shared TD target (the standard
"common target" trick for branching architectures -- see Tavakoli et al.,
2018). Double DQN instead selects each branch's next action with the online
network and evaluates it with the target network before averaging.

Saves trained weights to models/dqn_inventory.pt
"""
import random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from DQN import (
    BranchingDuelingQNetwork,
    preprocess_observation,
    ACTION_VALUES,
    NUM_PRODUCTS,
    NUM_BRANCH_ACTIONS,
    LAST_DAY_INDEX,
    REFERENCE_LEAD_TIMES,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Training-only reward shaping (Section 11: shaped/surrogate rewards are
# allowed during training; official leaderboard evaluation always uses the
# base reward/cost, which this never touches). ---
FUTILE_ORDER_PENALTY = 1.0  # extra penalty, in reward units, for an order that cannot arrive in time

# EXPERIMENTAL, OFF BY DEFAULT. Per-unit stockout costs (Rs 300-500) are
# roughly 60-100x per-unit holding cost (Rs 5/volume/day) in this
# environment, so biasing the agent toward holding-cost avoidance early in
# the episode generally works AGAINST lower total cost. Flip this on only
# to test that hypothesis yourself against USE_EARLY_HOLDING_SHAPING=False.
USE_EARLY_HOLDING_SHAPING = False
EARLY_HOLDING_WEIGHT = 0.5


def shape_reward(base_reward, step_info):
    """Return a training-time-only reward. Never affects the official cost
    used for local evaluation (evaluate_all_policies.py) or the leaderboard.
    """
    day = step_info["day"]
    days_remaining_after_today = LAST_DAY_INDEX - day
    order_quantities = step_info["order_quantities"]

    shaped = base_reward

    for product in range(3):
        if order_quantities[product] > 0 and days_remaining_after_today < REFERENCE_LEAD_TIMES[product]:
            shaped -= FUTILE_ORDER_PENALTY

    if USE_EARLY_HOLDING_SHAPING:
        early_weight = EARLY_HOLDING_WEIGHT * (days_remaining_after_today / LAST_DAY_INDEX)
        shaped -= early_weight * (step_info["costs"]["holding"] / 100.0)

    return shaped


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (
            torch.tensor(np.array(state), dtype=torch.float32, device=DEVICE),
            torch.tensor(np.array(action), dtype=torch.int64, device=DEVICE),
            torch.tensor(reward, dtype=torch.float32, device=DEVICE),
            torch.tensor(np.array(next_state), dtype=torch.float32, device=DEVICE),
            torch.tensor(done, dtype=torch.float32, device=DEVICE),
        )

    def __len__(self):
        return len(self.buffer)


def select_action_indices(branch_q, epsilon):
    """branch_q: (num_branches, actions_per_branch) tensor for ONE state.
    Returns a (num_branches,) numpy array of per-branch action indices.
    With probability epsilon, each branch explores independently
    (unstructured exploration); otherwise every branch acts greedily.
    """
    if random.random() < epsilon:
        return np.random.randint(0, NUM_BRANCH_ACTIONS, size=NUM_PRODUCTS)
    return torch.argmax(branch_q, dim=1).cpu().numpy()


def evaluate_agent(policy_net, eval_env, num_episodes=10):
    policy_net.eval()
    total_costs = []

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, info = eval_env.reset(seed=3000 + ep)
            ep_cost = 0.0
            done = False

            while not done:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                branch_q = policy_net(state_tensor).squeeze(0)  # (3, 11)
                action_indices = torch.argmax(branch_q, dim=1).cpu().numpy()

                obs, reward, terminated, truncated, step_info = eval_env.step(action_indices)
                ep_cost += step_info["costs"]["daily_total"]
                done = terminated or truncated

            total_costs.append(ep_cost)

    policy_net.train()
    return float(np.mean(total_costs)), float(np.std(total_costs))


def train():
    roll_number = "DA25M621"
    student_config = generate_student_config(roll_number)

    scenarios = ["stationary", "seasonal", "trend", "shock", "mixed", "random"]

    env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="random",
        domain_randomization=True,
    )

    eval_env = IndustrialInventoryEnv(
        student_config=student_config,
        scenario_mode="mixed",
        domain_randomization=True,
    )

    state_dim = 42

    policy_net = BranchingDuelingQNetwork(state_dim).to(DEVICE)
    target_net = BranchingDuelingQNetwork(state_dim).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=3e-4)
    loss_fn = nn.SmoothL1Loss()  # Huber Loss
    replay_buffer = ReplayBuffer(capacity=100000)

    num_episodes = 1000
    batch_size = 128
    gamma = 0.99
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_episodes = 750
    target_update_tau = 0.005

    best_eval_cost = float("inf")
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "dqn_inventory.pt"

    print(f"Starting Plain (Branching-Dueling) DQN Training on {DEVICE}...")
    print(f"Model will be saved to: {save_path}")

    total_steps = 0
    for episode in range(1, num_episodes + 1):
        # Rotate scenario mode for robust generalization
        scenario = scenarios[(episode - 1) % len(scenarios)]
        obs, info = env.reset(seed=episode, options={"scenario_mode": scenario})

        # Calculate current epsilon
        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * (episode / epsilon_decay_episodes),
        )

        episode_reward = 0.0
        episode_cost = 0.0
        done = False

        while not done:
            total_steps += 1
            state = preprocess_observation(obs)

            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                branch_q = policy_net(state_tensor).squeeze(0)  # (3, 11)
            action_indices = select_action_indices(branch_q, epsilon)

            next_obs, reward, terminated, truncated, step_info = env.step(action_indices)
            done = terminated or truncated
            next_state = preprocess_observation(next_obs)

            shaped_reward = shape_reward(reward, step_info)

            replay_buffer.push(state, action_indices, shaped_reward, next_state, done)
            obs = next_obs
            episode_reward += reward
            episode_cost += step_info["costs"]["daily_total"]

            # Optimize Policy Network
            if len(replay_buffer) >= batch_size:
                b_states, b_actions, b_rewards, b_next_states, b_dones = replay_buffer.sample(batch_size)
                # b_actions: (batch, 3)

                # Current per-branch Q-values for the taken actions
                current_branch_q = policy_net(b_states)  # (batch, 3, 11)
                current_q = current_branch_q.gather(2, b_actions.unsqueeze(2)).squeeze(2)  # (batch, 3)

                # Plain DQN target: max over the target network alone, per
                # branch, then averaged into ONE shared TD target (no
                # online-network action selection -- that is what
                # distinguishes Double DQN).
                with torch.no_grad():
                    next_branch_q = target_net(b_next_states)  # (batch, 3, 11)
                    max_next_q_per_branch = next_branch_q.max(dim=2)[0]  # (batch, 3)
                    mean_max_next_q = max_next_q_per_branch.mean(dim=1)  # (batch,)
                    target_q = b_rewards + (1.0 - b_dones) * gamma * mean_max_next_q  # (batch,)

                # Same shared target applied to every branch's TD error.
                target_q_expanded = target_q.unsqueeze(1).expand(-1, NUM_PRODUCTS)
                loss = loss_fn(current_q, target_q_expanded)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
                optimizer.step()

                # Soft update target network
                for target_param, policy_param in zip(target_net.parameters(), policy_net.parameters()):
                    target_param.data.copy_(
                        target_update_tau * policy_param.data + (1.0 - target_update_tau) * target_param.data
                    )

        if episode % 50 == 0 or episode == num_episodes:
            mean_cost, std_cost = evaluate_agent(policy_net, eval_env, num_episodes=10)
            print(
                f"Episode {episode:4d}/{num_episodes} | Epsilon: {epsilon:.3f} | "
                f"Ep Cost: {episode_cost:8.2f} | Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                torch.save(policy_net.state_dict(), save_path)
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")

    # Ensure model is saved at the end if not saved yet
    if not save_path.exists() or best_eval_cost == float("inf"):
        torch.save(policy_net.state_dict(), save_path)
        print(f"Saved final model checkpoint to {save_path}")

    print("Plain DQN Training Complete!")


if __name__ == "__main__":
    train()
