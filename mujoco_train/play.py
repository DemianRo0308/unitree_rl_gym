"""Deterministic rollout of a trained policy: records a video, exports TorchScript.

    python mujoco_train/play.py logs/g1_mujoco/<run>            # latest checkpoint, writes video
    python mujoco_train/play.py logs/g1_mujoco/<run> --vx 0.8 --seconds 20
    mjpython mujoco_train/play.py logs/g1_mujoco/<run> --viewer  # interactive viewer (macOS needs mjpython)

The exported policy (<run>/exported/policy.pt) takes the same 47-dim observation as
deploy/deploy_mujoco/deploy_mujoco.py, see deploy/deploy_mujoco/configs/g1_mujoco_train.yaml.
"""
import argparse
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import imageio
import mujoco
import mujoco.viewer
import numpy as np
import torch
from rsl_rl.modules import ActorCritic

from mujoco_train import config as C
from mujoco_train.g1_env import G1Batch
from mujoco_train.g1_model import build_model


def load_actor(path):
    if os.path.isdir(path):
        ckpts = glob.glob(os.path.join(path, "model_*.pt"))
        path = max(ckpts, key=lambda p: int(re.search(r"model_(\d+)", p).group(1)))
    ac = ActorCritic(C.env["num_observations"], C.env["num_privileged_obs"], C.env["num_actions"], **C.train["policy"])
    ac.load_state_dict(torch.load(path, map_location="cpu")["model_state_dict"])
    return ac.actor.eval(), path


def export(actor, ckpt_path):
    out_dir = os.path.join(os.path.dirname(ckpt_path), "exported")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "policy.pt")
    torch.jit.script(actor).save(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run directory (latest checkpoint) or a model_*.pt file")
    p.add_argument("--vx", type=float, default=0.5)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--viewer", action="store_true", help="interactive viewer instead of a video file")
    p.add_argument("--video", default=None, help="output mp4 (default: <run>/play_vx<vx>.mp4)")
    args = p.parse_args()

    actor, ckpt = load_actor(args.run)
    print(f"checkpoint: {ckpt}\nexported:   {export(actor, ckpt)}")

    # deterministic evaluation: no observation noise, fixed command, no randomization
    C.noise["add_noise"] = False
    C.commands["resampling_time"] = 1e6
    C.env["episode_length_s"] = 1e6
    env = G1Batch(1, "full", domain_rand=False, seed=0, model=build_model(visual=True))
    env.reset_all()
    env.episode_length[:] = 0
    env.commands[:] = [args.vx, args.vy, args.wz]
    obs, _ = env._observations()
    m, d = env.models[0], env.datas[0]

    steps = int(args.seconds / env.dt)
    start_xy = env.base_pos[0, :2].copy()
    vels, fell_at = [], None

    def policy_step():
        nonlocal obs
        with torch.no_grad():
            act = actor(torch.from_numpy(obs)).numpy()
        obs, _, _, done, _, _ = env.step(act)
        env.commands[:] = [args.vx, args.vy, args.wz]
        vels.append(env.base_lin_vel[0].copy())
        return bool(done[0])

    if args.viewer:
        with mujoco.viewer.launch_passive(m, d) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = env.pelvis
            for k in range(steps):
                if not v.is_running():
                    break
                t0 = time.time()
                if policy_step() and fell_at is None:
                    fell_at = k * env.dt
                v.sync()
                time.sleep(max(0.0, env.dt - (time.time() - t0)))
    else:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env.pelvis
        cam.distance, cam.azimuth, cam.elevation = 3.0, 135.0, -15.0
        frames = []
        for k in range(steps):
            if policy_step() and fell_at is None:
                fell_at = k * env.dt
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
        video = args.video or os.path.join(os.path.dirname(ckpt), f"play_vx{args.vx}.mp4")
        imageio.mimsave(video, frames, fps=int(round(1 / env.dt)))
        print(f"video:      {video}")

    vels = np.array(vels)
    dist = np.linalg.norm(env.base_pos[0, :2] - start_xy) if fell_at is None else float("nan")
    print(f"command (vx, vy, wz) = ({args.vx}, {args.vy}, {args.wz})")
    print(f"mean body-frame velocity: vx={vels[:, 0].mean():.3f} vy={vels[:, 1].mean():.3f} m/s")
    print(f"fell: {'no' if fell_at is None else f'yes, first at {fell_at:.2f}s (env auto-resets)'}")
    if fell_at is None:
        print(f"distance travelled: {dist:.2f} m in {args.seconds:.0f}s")


if __name__ == "__main__":
    main()
