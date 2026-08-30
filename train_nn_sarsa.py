"""
Train a Neural-Network SARSA agent for Industrial Inventory Control.

The on-policy sibling of train_nn_qlearning.py: same network architecture,
same "one network, no replay buffer, no target network" online update
style, but the bootstrap target uses Q(s', a') for the action the
epsilon-greedy BEHAVIOUR policy actually selects next (sampled BEFORE the
update, exactly like tabular SARSA / SARSA(lambda)), not a max over all
actions. This is the direct neural generalization of tabular SARSA, the
same way NN Q-Learning is the direct neural generalization of tabular
Q-Learning.

Saves trained weights to models/nn_sarsa_inventory.pt
"""
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from NNSARSA import (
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

    for product in range(3):
        if order_quantities[product] > 0 and days_remaining_after_today < REFERENCE_LEAD_TIMES[product]:
            shaped -= FUTILE_ORDER_PENALTY

    if USE_EARLY_HOLDING_SHAPING:
        early_weight = EARLY_HOLDING_WEIGHT * (days_remaining_after_today / LAST_DAY_INDEX)
        shaped -= early_weight * (step_info["costs"]["holding"] / 100.0)

    return shaped


def epsilon_greedy_index(q_net, state, epsilon, num_actions):
    if random.random() < epsilon:
        return random.randint(0, num_actions - 1)
    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        q_vals = q_net(state_tensor)
        return torch.argmax(q_vals, dim=1).item()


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
    save_path = model_dir / "nn_sarsa_inventory.pt"

    print(f"Starting Neural-Network SARSA Training on {DEVICE}...")
    print(f"Model will be saved to: {save_path}")

    for episode in range(1, num_episodes + 1):
        scenario = scenarios[(episode - 1) % len(scenarios)]
        obs, info = env.reset(seed=episode, options={"scenario_mode": scenario})

        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * (episode / epsilon_decay_episodes),
        )

        # SARSA needs the action actually taken at s chosen BEFORE
        # stepping, exactly like the tabular / TD(lambda) SARSA loops.
        state = preprocess_observation(obs)
        action_idx = epsilon_greedy_index(q_net, state, epsilon, num_actions)

        episode_reward = 0.0
        episode_cost = 0.0
        done = False

        while not done:
            action_tuple = JOINT_ACTIONS[action_idx]
            next_obs, reward, terminated, truncated, step_info = env.step(action_tuple)
            done = terminated or truncated
            next_state = preprocess_observation(next_obs)

            shaped_reward = shape_reward(reward, step_info)

            episode_reward += reward
            episode_cost += step_info["costs"]["daily_total"]

            # Choose the NEXT action now, using the same behaviour policy,
            # before computing the update -- this is what makes it SARSA
            # (on-policy) rather than Q-learning (off-policy, max-based).
            next_action_idx = epsilon_greedy_index(q_net, next_state, epsilon, num_actions)

            state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            current_q = q_net(state_tensor)[0, action_idx]

            with torch.no_grad():
                next_q = 0.0 if done else q_net(next_state_tensor)[0, next_action_idx].item()
            bootstrap = 0.0 if done else gamma * next_q
            target_q = torch.tensor(shaped_reward + bootstrap, dtype=torch.float32, device=DEVICE)

            loss = loss_fn(current_q, target_q)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
            optimizer.step()

            state = next_state
            action_idx = next_action_idx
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

    if not save_path.exists() or best_eval_cost == float("inf"):
        torch.save(q_net.state_dict(), save_path)
        print(f"Saved final model checkpoint to {save_path}")

    print("Neural-Network SARSA Training Complete!")


if __name__ == "__main__":
    train()
