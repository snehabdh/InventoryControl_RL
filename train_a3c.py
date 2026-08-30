"""
Train an A3C (Asynchronous Advantage Actor-Critic) agent for Industrial
Inventory Control.

What makes this genuinely a DIFFERENT technique from A2C (train_a2c.py),
not just a renamed copy: A2C is SYNCHRONOUS -- one environment (or a small
batch of them stepped in lockstep), one optimizer step per rollout, using
stable-baselines3. A3C is ASYNCHRONOUS -- multiple worker PROCESSES, each
running its OWN environment instance, computing gradients from its OWN
local rollout, and applying them directly to ONE SHARED network
(torch.nn.Module.share_memory()) with NO coordination or locking between
workers. This is the original "Hogwild!"-style design from Mnih et al.,
2016: workers occasionally overwrite each other's in-flight updates, and
that noise is an accepted, intentional part of how A3C explores and
avoids the need for a replay buffer or synchronized batching at all.

Implementation note / simplification vs. the original paper: the shared
network's PARAMETERS live in shared memory (torch's share_memory_()), so
every worker's optimizer.step() writes directly into the same underlying
tensors -- this is the asynchronous part. Each worker keeps its OWN local
Adam optimizer instance (rather than one Adam instance with shared moment
buffers across processes, as in the original paper's implementation) --
this trades a small amount of theoretical fidelity for robustness against
PyTorch-version-specific internals of the optimizer's private state, and
is a common, well-documented simplification. The asynchronous,
lock-free SHARED-PARAMETER update across independent worker processes --
the architecturally defining feature of A3C -- is unchanged.

Saves the trained shared network to models/a3c_inventory.pt
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.optim as optim
from torch.distributions import Categorical

from industrial_inventory_env import IndustrialInventoryEnv, generate_student_config
from A3C import (
    ActorCritic, preprocess_observation, NUM_PRODUCTS, NUM_BRANCH_ACTIONS,
    LAST_DAY_INDEX, REFERENCE_LEAD_TIMES,
)

DEVICE = torch.device("cpu")  # multiprocessing + shared memory here is CPU-only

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


def worker(rank, global_model, student_config, num_episodes, t_max, gamma, entropy_coef, lr, stop_flag):
    """One asynchronous A3C worker process. Runs its own environment,
    samples actions from (and computes gradients through) the SAME shared
    global_model, and steps its own Adam instance directly on
    global_model's parameters -- no local copy, no synchronization barrier.
    """
    # IMPORTANT: PyTorch's BLAS/OpenMP intra-op thread pool is initialized
    # lazily on first use. If a worker process was created by forking a
    # parent that had already used torch (spinning up that thread pool),
    # the forked child can inherit a half-initialized pool and deadlock on
    # its very first tensor op. Pinning each worker to a single thread
    # avoids that entirely and is the standard fix used by PyTorch's own
    # multiprocessing examples (including the original A3C example).
    torch.set_num_threads(1)

    torch.manual_seed(1234 + rank)
    np.random.seed(1234 + rank)

    scenarios = ["stationary", "seasonal", "trend", "shock", "mixed", "random"]
    env = IndustrialInventoryEnv(
        student_config=student_config, scenario_mode="random", domain_randomization=True
    )
    optimizer = optim.Adam(global_model.parameters(), lr=lr)

    for episode in range(1, num_episodes + 1):
        if stop_flag.value:
            break

        scenario = scenarios[(episode - 1) % len(scenarios)]
        seed = rank * 1_000_000 + episode
        obs, info = env.reset(seed=seed, options={"scenario_mode": scenario})
        done = False

        while not done:
            log_probs, values, rewards, entropies = [], [], [], []
            steps = 0

            while not done and steps < t_max:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                logits, value = global_model(state_tensor)  # logits (1,3,11), value (1,)

                action_indices = np.empty(NUM_PRODUCTS, dtype=np.int64)
                total_log_prob = 0.0
                total_entropy = 0.0
                for branch in range(NUM_PRODUCTS):
                    dist = Categorical(logits=logits[0, branch])
                    a = dist.sample()
                    action_indices[branch] = a.item()
                    total_log_prob = total_log_prob + dist.log_prob(a)
                    total_entropy = total_entropy + dist.entropy()

                next_obs, reward, terminated, truncated, step_info = env.step(action_indices)
                done = terminated or truncated
                shaped_reward = shape_reward(reward, step_info)

                log_probs.append(total_log_prob)
                values.append(value.squeeze(0))
                rewards.append(shaped_reward)
                entropies.append(total_entropy)

                obs = next_obs
                steps += 1

            # n-step bootstrap: 0 if the episode just ended, else the
            # shared model's own value estimate for the cut-off state.
            if done:
                bootstrap = 0.0
            else:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    _, boot_value = global_model(state_tensor)
                bootstrap = boot_value.item()

            returns = []
            R = bootstrap
            for r in reversed(rewards):
                R = r + gamma * R
                returns.insert(0, R)

            returns_tensor = torch.tensor(returns, dtype=torch.float32)
            values_tensor = torch.stack(values)
            log_probs_tensor = torch.stack(log_probs)
            entropy_tensor = torch.stack(entropies)

            advantages = returns_tensor - values_tensor
            policy_loss = -(log_probs_tensor * advantages.detach()).mean() - entropy_coef * entropy_tensor.mean()
            value_loss = advantages.pow(2).mean()
            loss = policy_loss + 0.5 * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(global_model.parameters(), max_norm=40.0)
            # Asynchronous, lock-free update: this worker's gradients are
            # applied directly to the SHARED parameters. Other workers may
            # be doing the same thing concurrently -- that is A3C, not a bug.
            optimizer.step()


def evaluate_agent(model, eval_env, num_episodes=10):
    model.eval()
    total_costs = []

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, info = eval_env.reset(seed=3000 + ep)
            ep_cost = 0.0
            done = False

            while not done:
                state = preprocess_observation(obs)
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                logits, _value = model(state_tensor)
                action_indices = torch.argmax(logits, dim=2).squeeze(0).numpy()

                obs, reward, terminated, truncated, step_info = eval_env.step(action_indices)
                ep_cost += step_info["costs"]["daily_total"]
                done = terminated or truncated

            total_costs.append(ep_cost)

    model.train()
    return float(np.mean(total_costs)), float(np.std(total_costs))


def train():
    roll_number = "DA25M621"
    student_config = generate_student_config(roll_number)

    state_dim = 42
    global_model = ActorCritic(state_dim).to(DEVICE)
    global_model.share_memory()

    num_workers = min(4, mp.cpu_count() or 2)
    episodes_per_worker = 400   # total training "episode budget" is num_workers * this
    t_max = 10                  # n-step rollout length before each async update
    gamma = 0.99
    entropy_coef = 0.01
    lr = 1e-4

    eval_env = IndustrialInventoryEnv(
        student_config=student_config, scenario_mode="mixed", domain_randomization=True
    )

    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_path = model_dir / "a3c_inventory.pt"

    print(f"Starting A3C Training on {DEVICE} with {num_workers} asynchronous workers...")
    print(f"Episodes per worker: {episodes_per_worker} (total budget: {num_workers * episodes_per_worker})")
    print(f"Model will be saved to: {save_path}")

    stop_flag = mp.Value("b", False)
    workers = []
    for rank in range(num_workers):
        p = mp.Process(
            target=worker,
            args=(rank, global_model, student_config, episodes_per_worker, t_max, gamma, entropy_coef, lr, stop_flag),
        )
        p.start()
        workers.append(p)

    # The main process does NOT train -- it just periodically evaluates the
    # live shared model (safe to read at any time) and checkpoints the
    # best one seen so far, while the workers keep updating it in the
    # background. This also means progress survives even if we need to
    # stop early: the best checkpoint so far is always on disk.
    best_eval_cost = float("inf")
    poll_seconds = 20
    start_time = time.time()

    try:
        while any(p.is_alive() for p in workers):
            time.sleep(poll_seconds)
            elapsed = time.time() - start_time
            mean_cost, std_cost = evaluate_agent(global_model, eval_env, num_episodes=10)
            alive = sum(p.is_alive() for p in workers)
            print(
                f"[{elapsed:6.0f}s] workers alive: {alive}/{num_workers} | "
                f"Eval Mean Cost: {mean_cost:8.2f} (±{std_cost:.1f})"
            )
            if mean_cost < best_eval_cost:
                best_eval_cost = mean_cost
                torch.save(global_model.state_dict(), save_path)
                print(f"  --> Saved new best model checkpoint to {save_path} (Cost: {best_eval_cost:.2f})")
    except KeyboardInterrupt:
        print("Interrupted -- signalling workers to stop and finishing up...")
        stop_flag.value = True

    for p in workers:
        p.join()

    # Final evaluation / checkpoint after all workers have finished.
    mean_cost, std_cost = evaluate_agent(global_model, eval_env, num_episodes=10)
    print(f"Final Eval Mean Cost: {mean_cost:.2f} (±{std_cost:.1f})")
    if mean_cost < best_eval_cost or not save_path.exists():
        torch.save(global_model.state_dict(), save_path)
        print(f"Saved final model checkpoint to {save_path}")

    print("A3C Training Complete!")


if __name__ == "__main__":
    train()
