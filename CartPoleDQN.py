import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from sklearn.preprocessing import StandardScaler


class CartPoleDQN:
    """
    Deep Q-Network (DQN) agent for the CartPole-v1 environment.

    - PyTorch: Q-networks (policy + target), optimizer, training loop.
    - Gymnasium: the CartPole-v1 environment (maintained successor to gym).
    - scikit-learn: StandardScaler for observation normalization.
    """

    def __init__(
        self,
        env_id: str = "CartPole-v1",
        seed: int = 42,
        lr: float = 1e-3,
        gamma: float = 1.0,
        batch_size: int = 64,
        buffer_size: int = 50_000,
        target_update_freq: int = 500,
        device: str | None = None,
    ):
        self.env_id = env_id
        self.seed = seed
        self.lr = lr
        self.gamma = gamma  # high gamma: CartPole is episodic and finite
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.target_update_freq = target_update_freq

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Exploration
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        # Filled in setup()
        self.env = None
        self.policy_net = None
        self.target_net = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.replay_buffer = deque(maxlen=buffer_size)
        self.scaler = None
        self.steps = 0

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def setup(self):
        """Create the environment, networks, optimizer and scaler."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.env = gym.make(self.env_id)
        self.env.action_space.seed(self.seed)

        n_obs = self.env.observation_space.shape[0]   # 4
        n_actions = self.env.action_space.n           # 2

        self.policy_net = nn.Sequential(
            nn.Linear(n_obs, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        ).to(self.device)

        self.target_net = nn.Sequential(
            nn.Linear(n_obs, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer.clear()
        self.steps = 0
        self.epsilon = 1.0

        self.scaler = None

        return self

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        """Normalize a single observation (1-D array)."""
        if self.scaler is None:
            return obs.astype(np.float32)
        return self.scaler.transform(obs.reshape(1, -1)).flatten()

    def _select_action(self, obs: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        obs_t = torch.as_tensor(
            self._normalize(obs), dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            return int(torch.argmax(self.policy_net(obs_t)).item())

    def _update_scaler(self, obs: np.ndarray):
        """Incrementally update the scaler with a new observation."""
        if self.scaler is None:
            self.scaler = StandardScaler()
        # Partial fit with a single sample
        self.scaler.partial_fit(obs.reshape(1, -1))

    def _replay(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = map(
            np.asarray, zip(*batch)
        )

        states = torch.as_tensor(
            self.scaler.transform(states), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            actions, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_states = torch.as_tensor(
            self.scaler.transform(next_states), dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            dones, dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        q_values = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            next_q = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.criterion(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return loss.item()

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    def train(
        self,
        total_timesteps: int = 20_000,
        eval_freq: int = 2_000,
        eval_episodes: int = 10,
        verbose: bool = True,
    ):
        """Train the agent for `total_timesteps` environment steps."""
        if self.env is None:
            self.setup()

        # Initialize scaler with a few real observations
        for _ in range(100):
            obs, _ = self.env.reset(seed=self.seed)
            self._update_scaler(obs)

        obs, _ = self.env.reset(seed=self.seed)
        episode_return = 0.0
        returns = []
        last_eval = 0

        for step in range(1, total_timesteps + 1):
            self.steps += 1

            # Update scaler with current observation
            self._update_scaler(obs)

            action = self._select_action(obs)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            self.replay_buffer.append(
                (obs, action, reward, next_obs, float(done))
            )

            obs, _ = self.env.reset() if done else (next_obs, None)
            episode_return += reward

            loss = self._replay()

            if done:
                returns.append(episode_return)
                episode_return = 0.0

            if self.steps % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if verbose and step - last_eval >= eval_freq:
                last_eval = step
                mean_return = (
                    float(np.mean(returns[-20:])) if returns else 0.0
                )
                print(
                    f"step {step:>6} | eps {self.epsilon:.3f} | "
                    f"mean return (last {min(len(returns), 20)} eps): "
                    f"{mean_return:.1f} | loss: "
                    f"{loss if loss is not None else float('nan'):.4f}"
                )

        self.env.close()
        return returns

    # ------------------------------------------------------------------ #
    # Evaluate
    # ------------------------------------------------------------------ #
    def evaluate(self, episodes: int = 20, render: bool = False) -> dict:
        """Evaluate the greedy policy over `episodes` episodes."""
        if self.env is None:
            self.setup()

        eval_env = gym.make(self.env_id, render_mode="human" if render else None)
        eval_env.action_space.seed(self.seed)

        returns, lengths = [], []
        for _ in range(episodes):
            obs, _ = eval_env.reset()
            done = False
            total, length = 0.0, 0

            while not done:
                action = self._select_action(obs)  # epsilon still applies
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                total += reward
                length += 1

            returns.append(total)
            lengths.append(length)

        eval_env.close()
        return {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_length": float(np.mean(lengths)),
            "max_length": int(np.max(lengths)),
            "min_length": int(np.min(lengths)),
        }

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, obs: np.ndarray) -> int:
        """Return the greedy action for a single observation."""
        if self.policy_net is None:
            raise RuntimeError("Call setup() before predict().")
        obs = np.asarray(obs, dtype=np.float32)
        obs_t = torch.as_tensor(
            self._normalize(obs), dtype=torch.float32, device=self.device
        )
        self.policy_net.eval()
        with torch.no_grad():
            return int(torch.argmax(self.policy_net(obs_t)).item())

    def predict_action_probs(self, obs: np.ndarray) -> np.ndarray:
        """Softmax action probabilities for a single observation."""
        if self.policy_net is None:
            raise RuntimeError("Call setup() before predict().")
        obs = np.asarray(obs, dtype=np.float32)
        obs_t = torch.as_tensor(
            self._normalize(obs), dtype=torch.float32, device=self.device
        )
        self.policy_net.eval()
        with torch.no_grad():
            return torch.softmax(self.policy_net(obs_t), dim=-1).cpu().numpy()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str = "cartpole_dqn.pt"):
        torch.save(
            {
                "policy_state_dict": self.policy_net.state_dict(),
                "scaler_mean": self.scaler.mean_,
                "scaler_scale": self.scaler.scale_,
            },
            path,
        )

    def load(self, path: str = "cartpole_dqn.pt"):
        if self.policy_net is None:
            self.setup()
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_state_dict"])
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.scaler.mean_ = ckpt["scaler_mean"]
        self.scaler.scale_ = ckpt["scaler_scale"]