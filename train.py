"""
train.py

Train a DQN agent on an Atari environment using Stable Baselines3.

Usage examples:
  python train.py --env BreakoutNoFrameskip-v4 --policy cnn --timesteps 100000
  python train.py --env BreakoutNoFrameskip-v4 --policy mlp --timesteps 50000

Notes:
 - For Atari use the NoFrameskip version (e.g. BreakoutNoFrameskip-v4).
 - This script saves the trained model to models/dqn_model.zip and stores Monitor logs under logs/.
"""

import argparse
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
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from gymnasium.wrappers import AtariPreprocessing
import torch


def make_env(env_id, log_dir):
    def _init():
        # For training we do not request human rendering
        # Create base env — for Gymnasium ALE use the v5 ids like 'ALE/Assault-v5'
        env = gym.make(env_id)

        # Apply standard Atari preprocessing: grayscale, resize to 84x84, frame_skip handled here
        try:
            env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True, noop_max=30)
        except Exception:
            # If AtariPreprocessing isn't available or fails, continue without it — later errors may occur
            pass

        # Monitor logs (one file per environment)
        env = Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))
        return env

    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="ALE/Assault-v5",
                        help="Gymnasium Atari env id")
    parser.add_argument("--policy", choices=["cnn", "mlp"], default="cnn",
                        help="Policy type to use (cnn or mlp)")
    parser.add_argument("--timesteps", type=int, default=200000,
                        help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.01, help="Final epsilon")
    parser.add_argument("--epsilon_fraction", type=float, default=0.1,
                        help="Fraction of training timesteps over which epsilon is annealed")
    parser.add_argument("--buffer_size", type=int, default=1000000, help="Replay buffer size")
    parser.add_argument("--logdir", type=str, default="./logs", help="Directory for logs and model")
    args = parser.parse_args()

    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Create vectorized env
    vec_env = DummyVecEnv([make_env(args.env, args.logdir)])

    # For image-based Atari, convert to channel-first and stack frames when using CNN policy
    if args.policy == "cnn":
        # VecTransposeImage will convert observations from HWC to CHW expected by SB3 CnnPolicy
        vec_env = VecTransposeImage(vec_env)
        n_stack = 4
        vec_env = VecFrameStack(vec_env, n_stack=n_stack)

    # Map policy name
    policy = "CnnPolicy" if args.policy == "cnn" else "MlpPolicy"

    # Map epsilon params to SB3 params: exploration_fraction is fraction of total timesteps
    exploration_fraction = max(1e-6, float(args.epsilon_fraction))

    print(f"Training DQN on {args.env} with policy={policy}, timesteps={args.timesteps}")
    print(f"lr={args.lr}, gamma={args.gamma}, batch_size={args.batch_size}, epsilon_start={args.epsilon_start}, epsilon_end={args.epsilon_end}, epsilon_fraction={exploration_fraction}")

    # Create model
    model = DQN(
        policy,
        vec_env,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        gamma=args.gamma,
        exploration_initial_eps=args.epsilon_start,
        exploration_final_eps=args.epsilon_end,
        exploration_fraction=exploration_fraction,
        tensorboard_log=args.logdir,
        verbose=1,
    )

    # Train
    model.learn(total_timesteps=args.timesteps)

    # Save model
    save_path = os.path.join("models", "dqn_model.zip")
    model.save(save_path)
    print(f"Saved trained model to {save_path}")

    # Close env
    vec_env.close()


if __name__ == "__main__":
    main()
