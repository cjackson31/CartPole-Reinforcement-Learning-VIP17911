
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# Load trained PPO model
model = PPO.load("models/cartpole_ppo")

# Create CartPole environment
env = gym.make("CartPole-v1")

# Number of evaluation episodes
episodes = 20

rewards = []

print("Starting PPO evaluation...\n")

for episode in range(episodes):

    observation, info = env.reset()
    terminated = False
    truncated = False
    total_reward = 0

    while not (terminated or truncated):

        # Predict action using trained model
        action, _states = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

    rewards.append(total_reward)

    print(f"Episode {episode + 1}: {total_reward}")

env.close()

# Calculate statistics
average_reward = np.mean(rewards)
std_reward = np.std(rewards)
best_reward = np.max(rewards)
worst_reward = np.min(rewards)

print("\n===== PPO EVALUATION RESULTS =====")
print(f"Average reward: {average_reward:.2f}")
print(f"Standard deviation: {std_reward:.2f}")
print(f"Best episode: {best_reward}")
print(f"Worst episode: {worst_reward}")
print(f"Total episodes: {episodes}")

