import sys
sys.path.append("D:/traffic-smart")

import torch
import numpy as np
from rl_agent.dqn_model import DQN
from rl.env.sign_env import SignDrivingEnv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "D:/traffic-smart/rl_agent/dqn_best.pth"

def evaluate(episodes=20):
    env = SignDrivingEnv()

    state_dim = 45
    action_dim = 3

    model = DQN(state_dim, action_dim).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    rewards = []

    print("Running evaluation...")

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for t in range(200):
            s = torch.tensor(state, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                action = int(torch.argmax(model(s)).item())

            state, reward, done, _ = env.step(action)
            total_reward += reward

            if done:
                break

        rewards.append(total_reward)
        print(f"Episode {ep+1}/{episodes}: Reward = {total_reward:.2f}")

    print("\nAverage Reward:", np.mean(rewards))
    print("Best Episode:", np.max(rewards))
    print("Worst Episode:", np.min(rewards))

if __name__ == "__main__":
    evaluate()
