"""
Train a REINFORCE-with-baseline agent for Industrial Inventory Control.

This is a genuinely different learning approach from every DQN-family
technique: it is on-policy, Monte-Carlo (updates once per COMPLETE episode
using the actual observed return, no bootstrapping), and exploration comes
from sampling a stochastic policy rather than epsilon-greedy over a value
function. Two separately parameterized networks are used, per the textbook
REINFORCE-with-baseline formulation (Sutton & Barto, ch. 13):

  - a policy network (actor) producing three independent per-product
    softmax distributions (see PolicyNetwork in REINFORCE.py);
  - a value network (baseline) predicting V(s), used ONLY to reduce the
    variance of the policy gradient -- it does not bootstrap the target the
    way a DQN target network does.

Saves the trained POLICY weights to models/reinforce_inventory.pt
(the baseline network is not needed at inference time and is not saved).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from REINFORCE import (
    PolicyNetwork, preprocess_observation, ACTION_VALUES, NUM_PRODUCTS, NUM_BRANCH_ACTIONS,
    LAST_DAY_INDEX, REFERENCE_LEAD_TIMES,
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


class ValueNetwork(nn.Module):
    """Independent state-value baseline V(s). Not saved / used at inference."""

    def __init__(self, state_dim=42):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def sample_action(policy_net, state_tensor):
    """Returns (action_indices: np.ndarray[3], total_log_prob: Tensor scalar,
    entropy: Tensor scalar) for ONE state."""
    logits = policy_net(state_tensor).squeeze(0)  # (3, 11)
    total_log_prob = 0.0
    total_entropy = 0.0
    action_indices = np.zeros(NUM_PRODUCTS, dtype=np.int64)
    for branch in range(NUM_PRODUCTS):
        dist = Categorical(logits=logits[branch])
        action = dist.sample()
        action_indices[branch] = action.item()
        total_log_prob = total_log_prob + dist.log_prob(action)
        total_entropy = total_entropy + dist.entropy()
    return action_indices, total_log_prob, total_entropy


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
                logits = policy_net(state_tensor).squeeze(0)
                action_indices = torch.argmax(logits, dim=1).cpu().numpy()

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
    policy_net = PolicyNetwork(state_dim).to(DEVICE)
    value_net = ValueNetwork(state_dim).to(DEVICE)

    policy_optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
    value_optimizer = optim.Adam(value_net.parameters(), lr=3e-4)

    # REINFORCE updates once per COMPLETE episode (Monte Carlo), so it
    # needs more episodes than the per-step-updating DQN family to see a
    # comparable number of gradient steps.
    num_episodes = 3000
    gamma = 0.99
    entropy_coef = 0.01

    best_eval_cost = float("inf")
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "reinforce_inventory.pt"

    print(f"Starting REINFORCE (with baseline) Training on {DEVICE}...")
    print(f"Model will be saved to: {save_path}")

    for episode in range(1, num_episodes + 1):
        scenario = scenarios[(episode - 1) % len(scenarios)]
        obs, info = env.reset(seed=episode, options={"scenario_mode": scenario})

        states = []
        log_probs = []
        entropies = []
        rewards = []
        episode_cost = 0.0
        done = False

        while not done:
            state = preprocess_observation(obs)
            state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            action_indices, log_prob, entropy = sample_action(policy_net, state_tensor)

            next_obs, reward, terminated, truncated, step_info = env.step(action_indices)
            done = terminated or truncated

            shaped_reward = shape_reward(reward, step_info)

            states.append(state)
            log_probs.append(log_prob)
            entropies.append(entropy)
            rewards.append(shaped_reward)
            episode_cost += step_info["costs"]["daily_total"]

            obs = next_obs

        # Discounted Monte-Carlo returns, computed backward over the
        # COMPLETE episode (this is what makes REINFORCE a Monte-Carlo
        # method rather than a bootstrapping one like the DQN family).
        returns = []
        running_return = 0.0
        for r in reversed(rewards):
            running_return = r + gamma * running_return
            returns.insert(0, running_return)

        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        states_tensor = torch.tensor(np.array(states), dtype=torch.float32, device=DEVICE)
        log_probs_tensor = torch.stack(log_probs)
        entropy_tensor = torch.stack(entropies)

        values = value_net(states_tensor)  # (T,)
        advantages = returns_tensor - values.detach()

        policy_loss = -(log_probs_tensor * advantages).mean() - entropy_coef * entropy_tensor.mean()
        value_loss = nn.functional.mse_loss(values, returns_tensor)

        policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
        policy_optimizer.step()

        value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), max_norm=10.0)
        value_optimizer.step()

        if episode % 100 == 0 or episode == num_episodes:
            mean_cost, std_cost = evaluate_agent(policy_net, eval_env, num_episodes=10)
            print(
                f"Episode {episode:4d}/{num_episodes} | "
                f"Ep Cost: {episode_cost:8.2f} | Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                torch.save(policy_net.state_dict(), save_path)
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")

    if not save_path.exists() or best_eval_cost == float("inf"):
        torch.save(policy_net.state_dict(), save_path)
        print(f"Saved final model checkpoint to {save_path}")

    print("REINFORCE Training Complete!")


if __name__ == "__main__":
    train()
