import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# Load trained PPO model
model = PPO.load("models/cartpole_ppo")

# Number of evaluation episodes
episodes = 20

# Store results
random_rewards = []
ppo_rewards = []

print("Starting agent comparison...\n")

# Evaluate both agents using the same environment seeds
for episode in range(episodes):

    seed = episode

    # -----------------------------
    # RANDOM AGENT
    # -----------------------------

    env = gym.make("CartPole-v1")

    observation, info = env.reset(seed=seed)

    # Seed the random action generator
    env.action_space.seed(seed + 10000)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

    random_rewards.append(total_reward)

    env.close()

    # -----------------------------
    # PPO AGENT
    # -----------------------------

    env = gym.make("CartPole-v1")

    observation, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        action, _states = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

    ppo_rewards.append(total_reward)

    env.close()

    print(
        f"Episode {episode + 1}: "
        f"Random = {random_rewards[-1]}, "
        f"PPO = {ppo_rewards[-1]}"
    )

# -----------------------------
# RESULTS
# -----------------------------

random_average = np.mean(random_rewards)
ppo_average = np.mean(ppo_rewards)

improvement = ppo_average - random_average

print("\n========== COMPARISON RESULTS ==========")

print(f"Random average reward: {random_average:.2f}")
print(f"PPO average reward: {ppo_average:.2f}")

print(f"Random standard deviation: {np.std(random_rewards):.2f}")
print(f"PPO standard deviation: {np.std(ppo_rewards):.2f}")

print(f"Average reward improvement: {improvement:.2f}")

print("\nPPO success rate:",
      f"{sum(r >= 500 for r in ppo_rewards) / episodes * 100:.1f}%")

print("Random success rate:",
      f"{sum(r >= 500 for r in random_rewards) / episodes * 100:.1f}%")

print("========================================")
