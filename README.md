# 🤖 DQN & Double DQN on CartPole-v1

A hands-on implementation of **Deep Q-Network (DQN)** and **Double DQN** using PyTorch to solve the classic `CartPole-v1` reinforcement learning environment.

---

## 📌 Overview

This project explores two popular value-based Reinforcement Learning algorithms:

| Algorithm | Description |
|-----------|-------------|
| **DQN** | Vanilla Deep Q-Network with experience replay |
| **Double DQN** | Improved variant that reduces overestimation bias using a separate target network |

Both models are trained on the **CartPole-v1** environment from [Gymnasium](https://gymnasium.farama.org/), where the goal is to balance a pole on a moving cart for as long as possible.

---

## 🧠 Algorithms Implemented

### 1. Vanilla DQN
- Neural network to approximate Q-values
- Epsilon-greedy action selection (decaying)
- Experience replay buffer (`deque`)
- MSE loss for Q-value optimization

### 2. Double DQN
- Separate **policy network** and **target network**
- Target network updated periodically (every 20 episodes)
- Action selected by policy net, evaluated by target net (reduces overestimation)
- **Gradient clipping** for training stability
- Larger replay buffer (50,000 transitions)

---

## 🏗️ Model Architecture

```
Input (4,) → Linear(128) → ReLU → Linear(128) → ReLU → Output (2,)
```

- **Input**: 4 state features (cart position, cart velocity, pole angle, pole angular velocity)
- **Output**: Q-values for 2 actions (push left / push right)

---

## ⚙️ Hyperparameters

| Parameter | DQN | Double DQN |
|-----------|-----|------------|
| Episodes | 300 | 800 |
| Gamma (γ) | 0.99 | 0.99 |
| Learning Rate | 0.001 | 0.0005 |
| Batch Size | 64 | 64 |
| Epsilon Start | 1.0 | 1.0 |
| Epsilon End | 0.01 | 0.01 |
| Epsilon Decay | 0.995 | 0.998 |
| Memory Size | 10,000 | 50,000 |
| Target Update | — | Every 20 episodes |

---

## 📊 Results

- DQN reaches decent rewards within ~100 episodes but shows instability
- Double DQN achieves significantly more **stable and higher rewards** over 800 episodes
- Training curves include raw rewards and a **20-episode moving average**

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install gymnasium torch matplotlib numpy
```

### Run the Notebook

Open the notebook in **Google Colab** (recommended, T4 GPU) or locally with Jupyter:

```bash
jupyter notebook Untitled29.ipynb
```

> ⚡ GPU is recommended for faster training but not required for CartPole.

---

## 📁 File Structure

```
├── Untitled29.ipynb    # Main notebook with DQN & Double DQN implementations
└── README.md           # Project documentation
```

---

## 🎮 Visualization

The notebook includes a `play_double_dqn()` function that renders the trained agent's gameplay frame-by-frame directly inside the notebook using `matplotlib` + `IPython.display`.

---

## 🔑 Key Concepts

- **Experience Replay**: Breaks correlation between consecutive samples
- **Target Network**: Stabilizes training by providing fixed Q-targets
- **Double DQN**: Uses policy net to *select* actions and target net to *evaluate* them, reducing Q-value overestimation
- **Gradient Clipping**: Prevents exploding gradients during backpropagation

---

## 📚 References

- [Playing Atari with Deep Reinforcement Learning (Mnih et al., 2013)](https://arxiv.org/abs/1312.5602)
- [Deep Reinforcement Learning with Double Q-learning (van Hasselt et al., 2015)](https://arxiv.org/abs/1509.06461)
- [Gymnasium Documentation](https://gymnasium.farama.org/)

---

## 📝 License

This project is open-source and free to use for educational purposes.
