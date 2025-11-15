"""
play.py

Load a saved DQN model and run a few episodes in an Atari environment.

Usage:
  python play.py --env ALE/Assault-v5 --model models/dqn_model.zip --episodes 5

This script uses deterministic actions (greedy) for evaluation.
"""

import argparse
import time
import os
# Ensure ALE (Atari) envs are registered with Gymnasium (registers ALE/*-v5 ids)
import gymnasium as gym
try:
    import ale_py
    if hasattr(ale_py, "register_v5_envs"):
        ale_py.register_v5_envs()
except Exception:
    # If ale_py is not available, env creation will fail later with a clear error
    pass
from gymnasium.wrappers import AtariPreprocessing
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3 import DQN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="ALE/Assault-v5",
                        help="Gymnasium Atari env id")
    parser.add_argument("--model", type=str, default="models/dqn_model.zip",
                        help="Path to the trained model zip file")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to play")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")

    # Environment creation
    def make_env():
        # For training we do not request human rendering
        # Create base env — for Gymnasium ALE use the v5 ids like 'ALE/Assault-v5'
        env = gym.make(args.env, render_mode="human")

        # Apply standard Atari preprocessing: grayscale, resize to 84x84, frame_skip handled here
        try:
            env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True, noop_max=30)
        except Exception:
            # If AtariPreprocessing isn't available or fails, continue without it — later errors may occur
            pass

        # Monitor logs (one file per environment)
        # env = Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))
        return env

    vec_env = DummyVecEnv([make_env])

    # For image-based Atari, convert to channel-first and stack frames when using CNN policy
    vec_env = VecTransposeImage(vec_env)
    n_stack = 4
    vec_env = VecFrameStack(vec_env, n_stack=n_stack)

    # Load model
    model = DQN.load(args.model)

    for ep in range(args.episodes):
        obs = vec_env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = vec_env.step(action)
            ep_reward += float(rewards[0])
            done = dones[0]
            time.sleep(0.01)
        print(f"Episode {ep+1} reward: {ep_reward}")

    vec_env.close()

if __name__ == "__main__":
    main()