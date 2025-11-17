"""
Simplified RL Environment for Traffic Sign Reaction
Compatible with DQN
"""

import numpy as np
import json
import random

# Load precomputed sign features
FEATURES_PATH = r"D:/traffic-smart/rl/sign_features.json"

with open(FEATURES_PATH, "r") as f:
    SIGN_FEATURES = json.load(f)


class SignDrivingEnv:
    """
    State = [speed, distance_to_sign, 43-dim perception vector]
    Action = 0 (maintain), 1 (brake), 2 (accelerate)
    Reward = correct response to sign + smooth driving
    """

    def __init__(self):
        self.max_speed = 100
        self.min_speed = 0

        self.speed = 30
        self.sign_name = None
        self.sign_vec = None
        self.distance = 100  # start far away

        self.done = False

    def reset(self):
        """Start new episode."""
        self.speed = random.randint(20, 60)
        self.distance = 100
        self.done = False

        # pick a random sign class
        self.sign_name = random.choice(list(SIGN_FEATURES.keys()))
        self.sign_vec = np.array(random.choice(SIGN_FEATURES[self.sign_name]))

        return self._get_state()

    def _get_state(self):
        """State = [speed, distance, sign_probs...]"""
        return np.concatenate([
            np.array([self.speed / 100, self.distance / 100]),
            self.sign_vec
        ]).astype(np.float32)

    def step(self, action):
        """
        action:
          0 = maintain
          1 = brake
          2 = accelerate
        """

        # Update speed
        if action == 1:
            self.speed = max(self.min_speed, self.speed - 10)
        elif action == 2:
            self.speed = min(self.max_speed, self.speed + 10)

        # Move closer to the sign
        self.distance -= self.speed * 0.1

        reward = 0.0

        # RULES:

        ### Speed Signs
        if "speed" in self.sign_name:
            limit = int(self.sign_name.replace("speed", ""))
            if self.speed <= limit:
                reward += 1.0  # obeying
            else:
                reward -= 1.0  # speeding

        ### Stop Sign
        if self.sign_name == "stop":
            if self.distance < 10 and self.speed == 0:
                reward += 2.0
            elif self.distance < 10 and self.speed > 0:
                reward -= 2.0

        ### No Entry
        if self.sign_name == "noentry":
            if self.distance < 10:
                reward -= 3.0  # cannot pass through

        ### Smooth driving
        reward += -abs(self.speed - 40) * 0.01

        # Episode ends when sign is reached
        if self.distance <= 0:
            self.done = True

        return self._get_state(), reward, self.done, {}

