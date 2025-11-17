import sys
sys.path.append("D:/traffic-smart")
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random



from rl_agent.dqn_model import DQN
from rl_agent.replay_buffer import ReplayBuffer
from rl.env.sign_env import SignDrivingEnv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_dqn(
    episodes=500,
    batch_size=64,
    gamma=0.99,
    lr=1e-3,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.995,
    target_update_interval=20,
    save_path="D:/traffic-smart/rl_agent/dqn_best.pth"
):

    env = SignDrivingEnv()

    state_dim = 45    # 2 values + 43 probability features
    action_dim = 3    # maintain, brake, accelerate

    policy_net = DQN(state_dim, action_dim).to(DEVICE)
    target_net = DQN(state_dim, action_dim).to(DEVICE)

    # Initialize target net
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity=50000)

    epsilon = eps_start
    best_reward = -999

    print("Starting DQN training on:", DEVICE)

    for ep in range(1, episodes + 1):
        state = env.reset()
        episode_reward = 0

        for t in range(200):  # max steps per episode
            # epsilon-greedy
            if random.random() < epsilon:
                action = random.randint(0, action_dim - 1)
            else:
                with torch.no_grad():
                    s = torch.tensor(state, dtype=torch.float32).to(DEVICE)
                    q_vals = policy_net(s)
                    action = int(torch.argmax(q_vals).item())

            # Step environment
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward

            # Save to buffer
            buffer.push(state, action, reward, next_state, done)
            state = next_state

            # Train if enough samples
            if len(buffer) > batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(batch_size)

                states      = torch.tensor(states, dtype=torch.float32).to(DEVICE)
                actions     = torch.tensor(actions).to(DEVICE)
                rewards     = torch.tensor(rewards).to(DEVICE)
                next_states = torch.tensor(next_states, dtype=torch.float32).to(DEVICE)
                dones       = torch.tensor(dones).to(DEVICE)

                # Q(s,a)
                q_vals = policy_net(states)
                q_val = q_vals.gather(1, actions.unsqueeze(1)).squeeze()

                # Q_target(s',a')
                with torch.no_grad():
                    next_q_vals = target_net(next_states)
                    next_q = torch.max(next_q_vals, dim=1)[0]
                    target = rewards + (1 - dones) * gamma * next_q

                loss = nn.MSELoss()(q_val, target)

                # Optimize
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        # Reward tracking & epsilon update
        epsilon = max(eps_end, epsilon * eps_decay)

        print(f"Episode {ep}/{episodes}  |  Reward: {episode_reward:.2f}  |  Epsilon: {epsilon:.3f}")

        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            torch.save(policy_net.state_dict(), save_path)
            print(f"[BEST MODEL] Saved with reward {best_reward:.2f}")

        # Update target network
        if ep % target_update_interval == 0:
            target_net.load_state_dict(policy_net.state_dict())
            print("Target network updated.")

    print("\nTraining complete. Best reward:", best_reward)


if __name__ == "__main__":
    train_dqn()
