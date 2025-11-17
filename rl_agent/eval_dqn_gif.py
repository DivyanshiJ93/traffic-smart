import sys
sys.path.append("D:/traffic-smart")

import torch
from rl_agent.dqn_model import DQN
from rl.env.sign_env import SignDrivingEnv
from rl_agent.render_utils import render_frame
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "D:/traffic-smart/rl_agent/dqn_best.pth"


def run_episode_gif(out_path="D:/traffic-smart/rl_agent/episode.gif"):
    env = SignDrivingEnv()
    state_dim, action_dim = 45, 3

    model = DQN(state_dim, action_dim).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    frames = []
    state = env.reset()

    for t in range(200):
        speed = state[0] * 100
        distance = state[1] * 100
        sign_name = env.sign_name

        # Render frame
        frame = render_frame(distance, speed, sign_name)
        frames.append(frame)

        # Select action
        s = torch.tensor(state, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            action = int(torch.argmax(model(s)).item())

        state, reward, done, _ = env.step(action)

        if done:
            break

    # Save as GIF
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=70,
        loop=0
    )

    print("Saved GIF:", out_path)


if __name__ == "__main__":
    run_episode_gif()
