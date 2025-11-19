# 🚗 Traffic-Smart: Intelligent Traffic Sign Recognition + RL Decision System

A complete end-to-end AI pipeline combining **Deep Learning (CNN / ResNet18)** for traffic sign recognition and **Reinforcement Learning (DQN)** for autonomous driving decisions in a custom simulation environment.

---

## 1. Overview

**Traffic-Smart** integrates:

1. **Traffic Sign Recognition** using a fine-tuned ResNet18 achieving **97.83% test accuracy** on the GTSRB dataset.  
2. **Feature Extraction** of probability vectors from the perception model.  
3. A **custom reinforcement learning environment** modeling speed, distance, and signs.  
4. A **Deep Q-Network (DQN)** agent that learns to obey traffic signs.  
5. **GIF simulation** demonstrating agent behavior.

This project demonstrates perception-to-action intelligence — a core component of autonomous driving systems.

---

## 2. Features

- Custom dataset preprocessing pipeline  
- Baseline CNN + fine-tuned ResNet18  
- Complete training, validation, and test scripts  
- Custom RL environment (no SUMO/CARLA needed)  
- DQN agent with replay buffer + target network  
- Simulation GIF showing driving behavior  
- Clean modular architecture  

---

## 3. Repository Structure

```
traffic-smart/
│
├── perception/
│   ├── preprocess.py
│   ├── dataset.py
│   ├── models_resnet.py
│   ├── train_resnet.py
│   ├── train_resnet_finetune.py
│   ├── eval_resnet.py
│   └── precompute_signs.py
│
├── rl/
│   ├── env/
│   │   └── sign_env.py
│   ├── sign_samples/
│   └── sign_features.json
│
├── rl_agent/
│   ├── dqn_model.py
│   ├── replay_buffer.py
│   ├── train_dqn.py
│   ├── eval_dqn.py
│   └── eval_dqn_gif.py
│
├── results/
└── README.md
```

---

## 4. CNN Results (Perception Module)

| Metric | Score |
|--------|--------|
| **Validation Accuracy** | **97.63%** |
| **Test Accuracy** | **97.83%** |
| **Model** | Fine-Tuned ResNet18 |

A confusion matrix and classification report are generated under `results/`.

---

## 5. Reinforcement Learning Results

After 500 episodes:

| Metric | Value |
|--------|--------|
| **Average Reward** | **29.92** |
| **Best Episode Reward** | **129.61** |
| **Worst Episode Reward** | **-11.45** |
| **Agent** | DQN |

**Agent learns to:**
- Stop at STOP signs  
- Avoid NO ENTRY  
- Follow speed limits  
- Drive smoothly  

Simulation GIF saved at:

```
rl_agent/episode.gif
```

---

## 6. How It Works

### 6.1 Perception (CNN)
- Preprocess GTSRB dataset  
- Train baseline CNN  
- Fine-tune ResNet18  
- Evaluate model  
- Extract probability vectors (43-dim)  
- Save embeddings to JSON  

### 6.2 Custom RL Environment
State contains:
```
[speed, distance_to_sign, sign_vector(43-dim)]
```

Actions:
```
0 = maintain speed
1 = brake
2 = accelerate
```

Reward functions enforce:
- Obeying speed limits  
- Stopping properly  
- Avoiding forbidden signs  
- Smooth driving behavior  

### 6.3 DQN Agent
- MLP policy network  
- Replay buffer  
- Target network  
- Epsilon-greedy exploration  

---

## 7. How to Run

### Step 1 — Create venv
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Train CNN
```
python -m perception.train_resnet
python -m perception.train_resnet_finetune
```

### Step 3 — Precompute Sign Features
```
python -m perception.precompute_signs
```

### Step 4 — Train RL Agent
```
python rl_agent/train_dqn.py
```

### Step 5 — Evaluate Agent
```
python rl_agent/eval_dqn.py
```

### Step 6 — Generate GIF
```
python rl_agent/eval_dqn_gif.py
```

---

## 8. Technologies Used

- Python  
- PyTorch  
- NumPy  
- PIL (Pillow)  
- Reinforcement Learning (DQN)  
- Transfer Learning (ResNet18)  
- Custom Environment Design  

---

## 9. Author

Divyanshi Jain
Email: divjain093@gmail.com



