"""
Train a Deep Q-Network (DQN) agent for Industrial Inventory Control.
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
from DQN import DQNNetwork, JOINT_ACTIONS, preprocess_observation, ACTION_VALUES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return (
            torch.tensor(np.array(state), dtype=torch.float32, device=DEVICE),
            torch.tensor(action, dtype=torch.int64, device=DEVICE),
            torch.tensor(reward, dtype=torch.float32, device=DEVICE),
            torch.tensor(np.array(next_state), dtype=torch.float32, device=DEVICE),
            torch.tensor(done, dtype=torch.float32, device=DEVICE),
        )

    def __len__(self):
        return len(self.buffer)


def evaluate_agent(policy_net, eval_env, num_episodes=10):
    policy_net.eval()
    total_costs = []
    
    with torch.no_grad():
        for ep in range(num_episodes):
            obs, info = eval_env.reset(seed=1000 + ep)
            ep_cost = 0.0
            done = False
            
            while not done:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                q_vals = policy_net(state_tensor)
                action_idx = torch.argmax(q_vals, dim=1).item()
                action_tuple = JOINT_ACTIONS[action_idx]
                
                obs, reward, terminated, truncated, step_info = eval_env.step(action_tuple)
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

    state_dim = 38
    num_actions = len(JOINT_ACTIONS)

    policy_net = DQNNetwork(state_dim, num_actions).to(DEVICE)
    target_net = DQNNetwork(state_dim, num_actions).to(DEVICE)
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

    print(f"Starting DQN Training on {DEVICE}...")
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
                    q_vals = policy_net(state_tensor)
                    action_idx = torch.argmax(q_vals, dim=1).item()

            action_tuple = JOINT_ACTIONS[action_idx]
            next_obs, reward, terminated, truncated, step_info = env.step(action_tuple)
            done = terminated or truncated
            next_state = preprocess_observation(next_obs)

            replay_buffer.push(state, action_idx, reward, next_state, done)
            obs = next_obs
            episode_reward += reward
            episode_cost += step_info["costs"]["daily_total"]

            # Optimize Policy Network
            if len(replay_buffer) >= batch_size:
                b_states, b_actions, b_rewards, b_next_states, b_dones = replay_buffer.sample(batch_size)
                
                # Current Q-values
                current_q = policy_net(b_states).gather(1, b_actions.unsqueeze(1)).squeeze(1)
                
                # Double DQN Target
                with torch.no_grad():
                    next_actions = torch.argmax(policy_net(b_next_states), dim=1, keepdim=True)
                    max_next_q = target_net(b_next_states).gather(1, next_actions).squeeze(1)
                    target_q = b_rewards + (1.0 - b_dones) * gamma * max_next_q

                loss = loss_fn(current_q, target_q)
                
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

    print("DQN Training Complete!")


if __name__ == "__main__":
    train()
