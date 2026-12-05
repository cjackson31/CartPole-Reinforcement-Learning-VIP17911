import gymnasium as gym

# Create the CartPole simulation
env = gym.make("CartPole-v1", render_mode="human")

observation, info = env.reset()

total_reward = 0
terminated = False
truncated = False

while not (terminated or truncated):

    # Choose a random action: move left or right
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

print("Simulation finished!")
print("Total reward:", total_reward)

env.close()
