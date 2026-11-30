"""Plot reward / episode-length curves (and per-term rewards) from tensorboard logs.

    python mujoco_train/plot_curves.py logs/g1_mujoco/<run_a> logs/g1_mujoco/<run_b> --out curves.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load(run_dir):
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    return {tag: ([e.step for e in ea.Scalars(tag)], [e.value for e in ea.Scalars(tag)]) for tag in ea.Tags()["scalars"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="curves.png")
    p.add_argument("--terms_out", default=None, help="also plot per-term episode rewards of the first run")
    args = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for run in args.runs:
        s = load(run)
        label = os.path.basename(os.path.normpath(run)).split("_", 2)[-1]
        for ax, tag in zip(axes, ["Train/mean_reward", "Train/mean_episode_length"]):
            if tag in s:
                ax.plot(*s[tag], label=label, linewidth=1.2)
    axes[0].set_title("Mean episode reward")
    axes[1].set_title("Mean episode length (steps @ 50 Hz, max 1000)")
    for ax in axes:
        ax.set_xlabel("PPO iteration")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)

    if args.terms_out:
        s = load(args.runs[0])
        tags = sorted(t for t in s if t.startswith("Episode/rew_"))
        cols = 4
        rows = (len(tags) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(14, 2.6 * rows), squeeze=False)
        for ax, tag in zip(axes.flat, tags):
            ax.plot(*s[tag], linewidth=1)
            ax.set_title(tag.replace("Episode/rew_", ""), fontsize=9)
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(tags):]:
            ax.axis("off")
        fig.suptitle("Per-term reward per second of episode (scaled), first run")
        fig.tight_layout()
        fig.savefig(args.terms_out, dpi=110)
        print("saved", args.terms_out)


if __name__ == "__main__":
    main()
