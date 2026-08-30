import numpy as np
from industrial_inventory_env import make_env
from A2C import run_policy
roll = "DA25M621"
# <-- Replace with your official roll number
costs = []
for ep in range(20):
    seed = 1000 + ep
    # Server uses seeds 1000..1019
    env = make_env(roll, scenario_mode="random", domain_randomization=True)
    obs, _ = env.reset(seed=seed)
    done = False
    ep_cost = 0.0
    while not done:
        act = np.asarray(run_policy(obs), dtype=np.int64)
        if np.any(act > 10):
            # Server auto-conversion logic
            act = env.quantities_to_action_indices(act)
        obs, reward, terminated, truncated, info = env.step(act)
        ep_cost += info["costs"]["daily_total"]
        done = terminated or truncated
    costs.append(ep_cost)
print("Avg public cost over 20 eps:", round(sum(costs)/len(costs), 2))