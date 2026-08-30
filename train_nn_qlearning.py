"""
Train a Neural-Network Q-Learning agent for Industrial Inventory Control.

This is the direct neural-network generalisation of tabular Q-learning:
ONE network, updated online after every single transition, with NO
experience replay buffer and NO separate target network. The bootstrap
target is computed from the same network that is being updated, using
whatever its current weights happen to be at that instant.

This is the design choice that makes the technique distinct from both DQN
and Double DQN, which stabilise training precisely by decorrelating updates
(replay buffer) and slowing down the bootstrap target (target network).
Expect this technique to be visibly noisier / less stable during training
than the other two -- that instability is itself part of what the project
report should discuss.

Saves trained weights to models/nnq_inventory.pt
"""
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from NNQLearning import (
    QNetwork, JOINT_ACTIONS, preprocess_observation, ACTION_VALUES,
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

    # Penalize orders placed too late to ever be received within the
    # episode. The base cost already implicitly penalizes this (the fixed
    # ordering cost is paid for nothing), but this sharpens the signal so
    # the agent learns to taper ordering near the end of the horizon faster.
    for product in range(3):
        if order_quantities[product] > 0 and days_remaining_after_today < REFERENCE_LEAD_TIMES[product]:
            shaped -= FUTILE_ORDER_PENALTY

    if USE_EARLY_HOLDING_SHAPING:
        early_weight = EARLY_HOLDING_WEIGHT * (days_remaining_after_today / LAST_DAY_INDEX)
        shaped -= early_weight * (step_info["costs"]["holding"] / 100.0)

    return shaped


def evaluate_agent(q_net, eval_env, num_episodes=10):
    q_net.eval()
    total_costs = []

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, info = eval_env.reset(seed=3000 + ep)
            ep_cost = 0.0
            done = False

            while not done:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q_vals = q_net(state_tensor)
                action_idx = torch.argmax(q_vals, dim=1).item()
                action_tuple = JOINT_ACTIONS[action_idx]

                obs, reward, terminated, truncated, step_info = eval_env.step(action_tuple)
                ep_cost += step_info["costs"]["daily_total"]
                done = terminated or truncated

            total_costs.append(ep_cost)

    q_net.train()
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
    num_actions = len(JOINT_ACTIONS)

    q_net = QNetwork(state_dim, num_actions).to(DEVICE)

    optimizer = optim.Adam(q_net.parameters(), lr=3e-4)
    loss_fn = nn.SmoothL1Loss()  # Huber Loss

    num_episodes = 1000
    gamma = 0.99
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_episodes = 750

    best_eval_cost = float("inf")
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "nnq_inventory.pt"

    print(f"Starting Neural-Network Q-Learning Training on {DEVICE}...")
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

            if random.random() < epsilon:
                action_idx = random.randint(0, num_actions - 1)
            else:
                with torch.no_grad():
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    q_vals = q_net(state_tensor)
                    action_idx = torch.argmax(q_vals, dim=1).item()

            action_tuple = JOINT_ACTIONS[action_idx]
            next_obs, reward, terminated, truncated, step_info = env.step(action_tuple)
            done = terminated or truncated
            next_state = preprocess_observation(next_obs)

            shaped_reward = shape_reward(reward, step_info)

            episode_reward += reward
            episode_cost += step_info["costs"]["daily_total"]

            # Online semi-gradient Q-learning update on THIS SINGLE
            # transition -- no replay buffer, no target network. The
            # bootstrap target uses q_net itself, so it moves as q_net
            # trains (unlike DQN / Double DQN, whose target network is
            # deliberately kept lagged).
            state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            current_q = q_net(state_tensor)[0, action_idx]

            with torch.no_grad():
                max_next_q = q_net(next_state_tensor).max(dim=1)[0].item()
            bootstrap = 0.0 if done else gamma * max_next_q
            target_q = torch.tensor(shaped_reward + bootstrap, dtype=torch.float32, device=DEVICE)

            loss = loss_fn(current_q, target_q)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
            optimizer.step()

            obs = next_obs

        if episode % 50 == 0 or episode == num_episodes:
            mean_cost, std_cost = evaluate_agent(q_net, eval_env, num_episodes=10)
            print(
                f"Episode {episode:4d}/{num_episodes} | Epsilon: {epsilon:.3f} | "
                f"Ep Cost: {episode_cost:8.2f} | Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                torch.save(q_net.state_dict(), save_path)
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")

    # Ensure model is saved at the end if not saved yet
    if not save_path.exists() or best_eval_cost == float("inf"):
        torch.save(q_net.state_dict(), save_path)
        print(f"Saved final model checkpoint to {save_path}")

    print("Neural-Network Q-Learning Training Complete!")


if __name__ == "__main__":
    train()
