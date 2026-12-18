# Q-Learning Pathfinding Game with Python and Tkinter

A practical Reinforcement Learning project that demonstrates how an intelligent agent can learn to navigate a grid-based environment using **Q-learning**.

The project uses the **FrozenLake-v1** environment from Gymnasium and provides a simple graphical interface built with Tkinter to train the agent and visualize its learned behavior.

## Project Overview

The agent learns to navigate a 4×4 FrozenLake environment, starting from an initial state and attempting to reach the goal while avoiding holes.

During training, the agent improves its action-selection strategy through repeated interaction with the environment and Q-value updates.

The project is designed as an educational example of fundamental reinforcement learning concepts and their implementation in Python.

## Key Features

- Q-learning algorithm with the standard Q-value update rule.
- Epsilon-greedy action selection.
- Exploration rate decay during training.
- Configurable learning rate and discount factor.
- Custom reward adjustments for specific environment events.
- Q-table representation of state-action values.
- Graphical training and evaluation workflow.
- Step-by-step visualization of the trained agent.
- Non-slippery 4×4 FrozenLake environment.

## Technologies Used

- **Python** – Core application and learning algorithm.
- **NumPy** – Q-table and numerical operations.
- **Gymnasium** – Reinforcement learning environment.
- **Tkinter** – Graphical user interface.
- **Threading** – Running the training process without blocking the GUI.

## Reinforcement Learning Approach

The project uses Q-learning, a model-free reinforcement learning algorithm.

The agent maintains a Q-table containing estimated values for state-action pairs and updates these values based on the rewards received from the environment.

The Q-learning update rule is:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]
\]

Where:

- \(s\): Current state
- \(a\): Selected action
- \(r\): Received reward
- \(s'\): Next state
- \(\alpha\): Learning rate
- \(\gamma\): Discount factor

The agent uses an epsilon-greedy strategy to balance exploration and exploitation. The exploration rate gradually decreases during training.

## Environment

The project uses the 4×4 FrozenLake environment with slippery movement disabled.

- **States:** 16
- **Actions:** 4
- **Environment:** FrozenLake-v1
- **Training episodes:** 1,000
- **Maximum steps per episode:** 100

Custom reward adjustments are applied during training to penalize falling into holes and actions that leave the agent in the same state.

## Graphical User Interface

The Tkinter interface provides two main operations:

1. **Train Model:** Starts the Q-learning training process.
2. **Run Result:** Runs the trained agent in the graphical FrozenLake environment.

Training runs in a separate thread to keep the graphical interface responsive.

## Installation

Install the required dependencies:

```bash
pip install numpy "gymnasium[toy-text]"
```

## Running the Project

Run the Python script:

```bash
python QL_TK.py
```

If your Python file has a different name, replace `QL_TK.py` with its actual filename.

## Learning Objectives

This project provides practical experience with:

- Fundamental reinforcement learning concepts.
- Q-learning and Q-table updates.
- Exploration versus exploitation.
- Epsilon-greedy action selection.
- Reward-based learning.
- State and action representations.
- Integrating reinforcement learning with a graphical Python application.

## Project Purpose

This project was developed as an educational reference for students interested in Artificial Intelligence, Machine Learning, and Reinforcement Learning.

**Author:** Nariman Zaeim Kohan

---

*An educational implementation of Q-learning using Python, Gymnasium, NumPy, and Tkinter.*
