# CartPole Reinforcement Learning Research

## Project Overview

This project investigates reinforcement learning through the Gymnasium CartPole-v1 simulation.

The objective is to train an artificial intelligence agent to balance a pole on a moving cart by choosing between two actions: moving left or moving right.

The project compares two approaches:

- **Random Agent:** Selects actions randomly without learning from previous outcomes.
- **PPO Agent:** Uses Proximal Policy Optimization (PPO), a reinforcement learning algorithm, to learn a policy that balances the pole for as long as possible.

The primary goal is to evaluate whether reinforcement learning can outperform random decision-making in a controlled simulation environment.

## Software and Environment

- Operating System: Ubuntu 22.04
- Python: 3.10.12
- Gymnasium: 1.4.0
- Stable-Baselines3: 2.9.2
- PyTorch: 2.14.1
- NumPy: 2.2.6
- Matplotlib: 3.10.9

## Project Structure

```text
CartPole-Research/
│
├── train_ppo.py
├── evaluate.py
├── compare_agents.py
├── plot_results.py
│
├── requirements.txt
├── requirements-full.txt
├── README.md
├── .gitignore
│
├── models/
│   └── cartpole_ppo.zip
│
└── results/
    ├── training_progress.png
    ├── agent_comparison.png
    └── evaluation_rewards.png
```

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create the required directories:

```bash
mkdir -p models results
```

## Running the Project

### 1. Train the PPO Agent

```bash
python train_ppo.py
```

The training program creates a PPO model and trains it for 50,000 requested timesteps.

Because PPO completes full rollout batches, the training run actually processes 51,200 timesteps.

The trained model is saved to:

```text
models/cartpole_ppo.zip
```

### 2. Evaluate the PPO Agent

```bash
python evaluate.py
```

This program loads the trained model and evaluates its performance over 20 episodes.

It calculates:
- Average reward
- Standard deviation
- Best episode
- Worst episode

### 3. Compare the Agents

```bash
python compare_agents.py
```

This program compares the random agent against the trained PPO agent across 20 evaluation episodes.

### 4. Generate Graphs

```bash
python plot_results.py
```

This generates three graphs in the `results/` directory:

1. PPO Training Progress
2. Random Agent vs PPO Agent
3. Evaluation Performance Across 20 Episodes

## Experimental Results

The PPO agent was trained for 51,200 actual timesteps.

During training, its rolling mean episode reward increased from approximately 21.5 to 411.

The trained agent was then evaluated over 20 episodes and compared against a random-action agent.

| Performance Metric | Random Agent | PPO Agent |
|---|---:|---:|
| Average Reward | 25.15 | 500.00 |
| Standard Deviation | 10.48 | 0.00 |
| Best Episode | 47 | 500 |
| Worst Episode | 10 | 500 |
| Success Rate | 0% | 100% |

The PPO agent achieved the maximum episode reward of 500 in all 20 evaluation episodes.

In CartPole-v1, 500 is the maximum episode length. Therefore, these results indicate that the trained agent consistently maintained balance for the full episode duration.

## Conclusions

The experiment demonstrates that a reinforcement learning agent can substantially outperform a random-action baseline in the CartPole simulation.

The PPO agent learned a decision-making policy that consistently maintained the pole's balance throughout the maximum episode duration.

The results provide evidence of successful reinforcement learning within this controlled environment. However, the experiment is limited to a simulated task and a relatively small evaluation sample of 20 episodes. Additional training runs and evaluation seeds would help establish how consistently the results generalize.

## References

- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
