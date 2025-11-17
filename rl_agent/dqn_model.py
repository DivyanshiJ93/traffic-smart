import torch
import torch.nn as nn
import torch.nn.functional as F

class DQN(nn.Module):
    """
    Simple MLP-based DQN for SignDrivingEnv
    State size = 45 (2 values + 43 sign vector)
    Actions = 3 (maintain, brake, accelerate)
    """

    def __init__(self, state_dim=45, action_dim=3):
        super(DQN, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)
