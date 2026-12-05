import matplotlib.pyplot as plt
import numpy as np
import os

# Create results directory
os.makedirs("results", exist_ok=True)

# Training data from your PPO training log
timesteps = np.arange(2048, 51201, 2048)

training_rewards = [
    21.5, 26.4, 34.7, 47.4, 61.7,
    78.3, 96.6, 115, 130, 147,
    167, 186, 203, 224, 242,
    259, 276, 293, 311, 327,
    345, 362, 377, 396, 411
]

# Evaluation data
random_rewards = [
    31, 41, 20, 17, 10, 11, 30, 47, 28, 34,
    21, 31, 19, 18, 21, 15, 15, 41, 36, 17
]

ppo_rewards = [500] * 20

episodes = range(1, 21)

# Graph 1: PPO Training Progress
plt.figure()
plt.plot(timesteps, training_rewards, marker="o")
plt.xlabel("Training Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("PPO Training Progress")
plt.grid(True)
plt.savefig("results/training_progress.png", dpi=300)
plt.close()

# Graph 2: Average Reward Comparison
plt.figure()
agents = ["Random Agent", "PPO Agent"]
averages = [np.mean(random_rewards), np.mean(ppo_rewards)]

plt.bar(agents, averages)
plt.ylabel("Average Episode Reward")
plt.title("Random Agent vs PPO Agent")
plt.ylim(0, 525)
plt.grid(axis="y")
plt.savefig("results/agent_comparison.png", dpi=300)
plt.close()

# Graph 3: Individual Episode Rewards
plt.figure()
plt.plot(episodes, random_rewards, marker="o", label="Random Agent")
plt.plot(episodes, ppo_rewards, marker="o", label="PPO Agent")
plt.xlabel("Evaluation Episode")
plt.ylabel("Episode Reward")
plt.title("Evaluation Performance Across 20 Episodes")
plt.xticks(range(1, 21))
plt.ylim(0, 525)
plt.legend()
plt.grid(True)
plt.savefig("results/evaluation_rewards.png", dpi=300)
plt.close()

print("All graphs successfully generated!")
print("Saved in the results/ directory.")
