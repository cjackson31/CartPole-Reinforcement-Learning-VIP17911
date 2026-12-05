
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# Create CartPole environment
env = make_vec_env("CartPole-v1", n_envs=1)

# Initialize PPO agent
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1
)

# Train the agent
print("Starting PPO training...")

model.learn(total_timesteps=50000)

# Save trained model
model.save("models/cartpole_ppo")

print("Training complete!")
print("Model saved to models/cartpole_ppo")

env.close()

