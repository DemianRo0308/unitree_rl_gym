"""Train a G1 walking policy with rsl_rl PPO on CPU MuJoCo.

    python mujoco_train/train.py --run_name full_reward --max_iterations 1500
    python mujoco_train/train.py --run_name full_dr --domain_rand --resume logs/g1_mujoco/<run>/model_1500.pt

Logs (tensorboard + checkpoints) go to logs/g1_mujoco/<date>_<run_name>/.
"""
import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from rsl_rl.runners import OnPolicyRunner

from legged_gym import LEGGED_GYM_ROOT_DIR
from mujoco_train import config as C
from mujoco_train.g1_env import G1VecEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="")
    p.add_argument("--reward_set", default="full", choices=list(C.REWARD_SETS))
    p.add_argument("--max_iterations", type=int, default=1500)
    p.add_argument("--num_envs", type=int, default=C.env["num_envs"])
    p.add_argument("--num_workers", type=int, default=C.env["num_workers"])
    p.add_argument("--domain_rand", action="store_true")
    p.add_argument("--resume", default=None, help="checkpoint .pt to continue from")
    p.add_argument("--seed", type=int, default=C.train["seed"])
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    env = G1VecEnv(args.num_envs, args.num_workers, args.reward_set, args.domain_rand, args.seed)

    stamp = datetime.now().strftime("%b%d_%H-%M-%S")
    log_dir = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", "g1_mujoco", f"{stamp}_{args.run_name}")
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "args.json"), "w") as f:
        json.dump(vars(args) | {"reward_scales": C.REWARD_SETS[args.reward_set]}, f, indent=2)

    runner = OnPolicyRunner(env, C.train, log_dir, device="cpu")
    if args.resume:
        runner.load(args.resume, load_optimizer=True)
        print(f"resumed from {args.resume}")
    try:
        runner.learn(num_learning_iterations=args.max_iterations)
    finally:
        env.close()


if __name__ == "__main__":
    main()
