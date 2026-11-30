"""G1 walking environment on MuJoCo (CPU), exposed as an rsl_rl VecEnv.

G1Batch simulates a block of robots in one process with numpy; G1VecEnv spreads the
blocks over worker processes and hands torch tensors to rsl_rl.
Observation / reward / termination logic follows legged_gym/envs/base/legged_robot.py
and legged_gym/envs/g1/g1_env.py.
"""
import copy
import multiprocessing as mp

import mujoco
import numpy as np
import torch
from rsl_rl.env import VecEnv

from mujoco_train import config as C
from mujoco_train.g1_model import build_model


def quat_rotate_inverse(q, v):
    """Rotate world-frame vectors v (N,3) into the body frame of quaternions q (N,4, wxyz)."""
    w, u = q[:, :1], q[:, 1:]
    return (v * (2.0 * w ** 2 - 1.0)
            - 2.0 * w * np.cross(u, v)
            + 2.0 * u * np.sum(u * v, axis=1, keepdims=True))


def roll_pitch(q):
    w, x, y, z = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


class G1Batch:
    """num_envs G1 robots, each with its own MjModel (for per-robot randomization) and MjData."""

    def __init__(self, num_envs, reward_set="full", domain_rand=False, seed=0, model=None):
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.base_model = model if model is not None else build_model(visual=False)
        self.base_model.opt.timestep = C.env["sim_dt"]
        self.models = [copy.deepcopy(self.base_model) for _ in range(num_envs)]
        self.datas = [mujoco.MjData(m) for m in self.models]

        m = self.base_model
        self.dt = C.env["sim_dt"] * C.env["decimation"]
        self.max_episode_length = int(np.ceil(C.env["episode_length_s"] / self.dt))
        self.default_q = np.array(C.env["default_joint_angles"])
        self.kp = np.array(C.control["kp"], dtype=np.float64)
        self.kd = np.array(C.control["kd"], dtype=np.float64)
        self.torque_limits = np.array(C.control["torque_limits"], dtype=np.float64)
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in C.JOINT_NAMES])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in C.JOINT_NAMES])
        rng_lo, rng_hi = m.jnt_range[[m.joint(j).id for j in C.JOINT_NAMES]].T
        mid, half = (rng_lo + rng_hi) / 2, (rng_hi - rng_lo) / 2 * C.rewards["soft_dof_pos_limit"]
        self.soft_lo, self.soft_hi = mid - half, mid + half

        self.foot_bodies = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.foot_geoms = [set(np.where(m.geom_bodyid == b)[0]) for b in self.foot_bodies]
        self.floor_geom = m.geom("floor").id
        self.pelvis = m.body("pelvis").id
        self.pelvis_mass = m.body_mass[self.pelvis]

        self.reward_scales = {k: v * self.dt for k, v in C.REWARD_SETS[reward_set].items()}
        self.domain_rand = domain_rand
        self.push_interval = int(np.ceil(C.domain_rand["push_interval_s"] / self.dt))
        self.resample_interval = int(np.ceil(C.commands["resampling_time"] / self.dt))

        ns = C.normalization
        self.cmd_scale = np.array(ns["cmd_scale"])
        nz = C.noise
        lvl = nz["noise_level"] if nz["add_noise"] else 0.0
        self.noise_vec = np.zeros(C.env["num_observations"])
        self.noise_vec[0:3] = nz["ang_vel"] * lvl * ns["ang_vel"]
        self.noise_vec[3:6] = nz["gravity"] * lvl
        self.noise_vec[9:21] = nz["dof_pos"] * lvl * ns["dof_pos"]
        self.noise_vec[21:33] = nz["dof_vel"] * lvl * ns["dof_vel"]

        n = num_envs
        self.actions = np.zeros((n, 12))
        self.last_actions = np.zeros((n, 12))
        self.last_dq = np.zeros((n, 12))
        self.torques = np.zeros((n, 12))
        self.commands = np.zeros((n, 3))
        self.episode_length = np.zeros(n, dtype=np.int64)
        self.motor_strength = np.ones(n)
        self.episode_sums = {k: np.zeros(n) for k in self.reward_scales}
        self.last_feet_pos = np.zeros((n, 2, 3))
        self.reset_all()

    # ------------------------------------------------------------------ reset
    def reset_all(self):
        self._reset(np.arange(self.n))
        # spread episodes out so resets don't all happen on the same step
        self.episode_length[:] = self.rng.integers(0, self.max_episode_length, self.n)
        self._refresh_state()
        self.last_feet_pos[:] = self.feet_pos
        return self._observations()

    def _reset(self, ids):
        for i in ids:
            mdl, d = self.models[i], self.datas[i]
            if self.domain_rand:
                dr = C.domain_rand
                mdl.geom_friction[:, 0] = self.rng.uniform(*dr["friction_range"])
                mdl.body_mass[self.pelvis] = self.pelvis_mass + self.rng.uniform(*dr["added_mass_range"])
                self.motor_strength[i] = self.rng.uniform(*dr["motor_strength_range"])
            else:
                mdl.geom_friction[:, 0] = 1.0
                mdl.body_mass[self.pelvis] = self.pelvis_mass
                self.motor_strength[i] = 1.0
            mujoco.mj_resetData(mdl, d)
            d.qpos[2] = C.env["init_height"]
            d.qpos[self.qadr] = self.default_q * self.rng.uniform(0.5, 1.5, 12)
            d.qvel[:6] = self.rng.uniform(-0.5, 0.5, 6)
            mujoco.mj_forward(mdl, d)
        self.actions[ids] = 0
        self.last_actions[ids] = 0
        self.episode_length[ids] = 0
        self._resample_commands(ids)

    def _resample_commands(self, ids):
        if len(ids) == 0:
            return
        c = C.commands
        self.commands[ids, 0] = self.rng.uniform(*c["lin_vel_x"], len(ids))
        self.commands[ids, 1] = self.rng.uniform(*c["lin_vel_y"], len(ids))
        self.commands[ids, 2] = self.rng.uniform(*c["ang_vel_yaw"], len(ids))
        small = np.linalg.norm(self.commands[ids, :2], axis=1) < 0.2
        self.commands[np.asarray(ids)[small], :2] = 0.0

    # ------------------------------------------------------------------ step
    def step(self, actions):
        clip = C.control["clip_actions"]
        self.actions[:] = np.clip(actions, -clip, clip)
        targets = self.default_q + C.control["action_scale"] * self.actions
        for i in range(self.n):
            d = self.datas[i]
            mdl = self.models[i]
            tgt, s = targets[i], self.motor_strength[i]
            for _ in range(C.env["decimation"]):
                tau = self.kp * (tgt - d.qpos[self.qadr]) - self.kd * d.qvel[self.dadr]
                tau = np.clip(tau * s, -self.torque_limits, self.torque_limits)
                d.ctrl[:] = tau
                mujoco.mj_step(mdl, d)
            self.torques[i] = tau

        self.episode_length += 1
        self._refresh_state()

        resample = np.where(self.episode_length % self.resample_interval == 0)[0]
        self._resample_commands(resample)
        if self.domain_rand:
            push = np.where(self.episode_length % self.push_interval == 0)[0]
            v = C.domain_rand["max_push_vel_xy"]
            for i in push:
                self.datas[i].qvel[:2] = self.rng.uniform(-v, v, 2)

        rew = self._compute_reward()
        roll, pitch = roll_pitch(self.base_quat)
        terminated = ((np.abs(roll) > C.termination["max_roll"])
                      | (np.abs(pitch) > C.termination["max_pitch"])
                      | (self.base_pos[:, 2] < C.termination["min_base_height"]))
        time_out = self.episode_length >= self.max_episode_length
        done = terminated | time_out

        ids = np.where(done)[0]
        ep_info = None
        if len(ids):
            ep_info = {k: (v[ids].sum(), len(ids)) for k, v in self.episode_sums.items()}
            for v in self.episode_sums.values():
                v[ids] = 0
            self._reset(ids)
            self._refresh_state(ids)
            self.last_feet_pos[ids] = self.feet_pos[ids]

        self.last_actions[:] = self.actions
        self.last_dq[:] = self.dq
        obs, priv = self._observations()
        return obs, priv, rew, done, time_out, ep_info

    def _refresh_state(self, ids=None):
        if ids is None:
            self.q = np.empty((self.n, 12))
            self.dq = np.empty((self.n, 12))
            self.base_pos = np.empty((self.n, 3))
            self.base_quat = np.empty((self.n, 4))
            self.lin_vel_w = np.empty((self.n, 3))
            self.ang_vel = np.empty((self.n, 3))
            self.feet_pos = np.empty((self.n, 2, 3))
            self.feet_contact = np.zeros((self.n, 2), dtype=bool)
            ids = range(self.n)
        for i in ids:
            d = self.datas[i]
            self.q[i] = d.qpos[self.qadr]
            self.dq[i] = d.qvel[self.dadr]
            self.base_pos[i] = d.qpos[:3]
            self.base_quat[i] = d.qpos[3:7]
            self.lin_vel_w[i] = d.qvel[:3]
            self.ang_vel[i] = d.qvel[3:6]          # free joint angular velocity is already in body frame
            self.feet_pos[i] = d.xpos[self.foot_bodies]
            self.feet_contact[i] = False
            for g1, g2 in d.contact.geom[: d.ncon]:
                other = g2 if g1 == self.floor_geom else g1 if g2 == self.floor_geom else -1
                for f in range(2):
                    if other in self.foot_geoms[f]:
                        self.feet_contact[i, f] = True
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.lin_vel_w)
        self.gravity = quat_rotate_inverse(self.base_quat, np.tile([0.0, 0.0, -1.0], (self.n, 1)))
        phase = (self.episode_length * self.dt) % C.env["gait_period"] / C.env["gait_period"]
        self.phase = phase
        self.leg_phase = np.stack([phase, (phase + 0.5) % 1.0], axis=1)

    def _observations(self):
        ns = C.normalization
        sin_p = np.sin(2 * np.pi * self.phase)[:, None]
        cos_p = np.cos(2 * np.pi * self.phase)[:, None]
        obs = np.concatenate([
            self.ang_vel * ns["ang_vel"],
            self.gravity,
            self.commands * self.cmd_scale,
            (self.q - self.default_q) * ns["dof_pos"],
            self.dq * ns["dof_vel"],
            self.actions,
            sin_p, cos_p,
        ], axis=1)
        priv = np.concatenate([self.base_lin_vel * ns["lin_vel"], obs], axis=1)
        obs = obs + (2 * self.rng.random(obs.shape) - 1) * self.noise_vec
        c = ns["clip_observations"]
        return np.clip(obs, -c, c).astype(np.float32), np.clip(priv, -c, c).astype(np.float32)

    # ------------------------------------------------------------------ rewards
    def _compute_reward(self):
        feet_vel = (self.feet_pos - self.last_feet_pos) / self.dt
        self.last_feet_pos[:] = self.feet_pos
        r = C.rewards
        terms = {
            "tracking_lin_vel": lambda: np.exp(-np.sum((self.commands[:, :2] - self.base_lin_vel[:, :2]) ** 2, 1) / r["tracking_sigma"]),
            "tracking_ang_vel": lambda: np.exp(-(self.commands[:, 2] - self.ang_vel[:, 2]) ** 2 / r["tracking_sigma"]),
            "alive": lambda: np.ones(self.n),
            "torques": lambda: np.sum(self.torques ** 2, 1),
            "lin_vel_z": lambda: self.base_lin_vel[:, 2] ** 2,
            "ang_vel_xy": lambda: np.sum(self.ang_vel[:, :2] ** 2, 1),
            "orientation": lambda: np.sum(self.gravity[:, :2] ** 2, 1),
            "base_height": lambda: (self.base_pos[:, 2] - r["base_height_target"]) ** 2,
            "dof_acc": lambda: np.sum(((self.last_dq - self.dq) / self.dt) ** 2, 1),
            "dof_vel": lambda: np.sum(self.dq ** 2, 1),
            "action_rate": lambda: np.sum((self.last_actions - self.actions) ** 2, 1),
            "dof_pos_limits": lambda: np.sum(np.clip(self.soft_lo - self.q, 0, None) + np.clip(self.q - self.soft_hi, 0, None), 1),
            "hip_pos": lambda: np.sum(self.q[:, [1, 2, 7, 8]] ** 2, 1),
            "contact_no_vel": lambda: np.sum((feet_vel * self.feet_contact[:, :, None]) ** 2, (1, 2)),
            "feet_swing_height": lambda: np.sum((self.feet_pos[:, :, 2] - r["swing_height_target"]) ** 2 * ~self.feet_contact, 1),
            "contact": lambda: np.sum(self.feet_contact == (self.leg_phase < 0.55), 1).astype(np.float64),
        }
        rew = np.zeros(self.n)
        for name, scale in self.reward_scales.items():
            term = terms[name]() * scale
            rew += term
            self.episode_sums[name] += term
        if r["only_positive_rewards"]:
            rew = np.clip(rew, 0.0, None)
        return rew


# ---------------------------------------------------------------------- multiprocessing
def _worker(conn, num_envs, reward_set, domain_rand, seed):
    torch.set_num_threads(1)
    batch = G1Batch(num_envs, reward_set, domain_rand, seed)
    conn.send(batch.reset_all())
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            conn.send(batch.step(arg))
        elif cmd == "reset":
            conn.send(batch.reset_all())
        elif cmd == "close":
            conn.close()
            return


class G1VecEnv(VecEnv):
    def __init__(self, num_envs=None, num_workers=None, reward_set="full", domain_rand=False, seed=0):
        self.num_envs = num_envs or C.env["num_envs"]
        num_workers = num_workers or C.env["num_workers"]
        self.num_obs = C.env["num_observations"]
        self.num_privileged_obs = C.env["num_privileged_obs"]
        self.num_actions = C.env["num_actions"]
        self.dt = C.env["sim_dt"] * C.env["decimation"]
        self.max_episode_length = int(np.ceil(C.env["episode_length_s"] / self.dt))
        self.max_episode_length_s = C.env["episode_length_s"]
        self.device = "cpu"
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.extras = {}

        sizes = [len(a) for a in np.array_split(np.arange(self.num_envs), num_workers)]
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w, n in enumerate(sizes):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, n, reward_set, domain_rand, seed * 1000 + w), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        self.sizes = sizes
        self._set_obs([c.recv() for c in self.conns])

    def _set_obs(self, results):
        self.obs_buf = torch.from_numpy(np.concatenate([r[0] for r in results]))
        self.privileged_obs_buf = torch.from_numpy(np.concatenate([r[1] for r in results]))

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def reset(self, env_ids=None):
        for c in self.conns:
            c.send(("reset", None))
        self._set_obs([c.recv() for c in self.conns])
        return self.obs_buf, self.privileged_obs_buf

    def step(self, actions):
        a = actions.detach().cpu().numpy().astype(np.float64)
        start = 0
        for c, n in zip(self.conns, self.sizes):
            c.send(("step", a[start:start + n]))
            start += n
        results = [c.recv() for c in self.conns]
        self._set_obs(results)
        self.rew_buf = torch.from_numpy(np.concatenate([r[2] for r in results])).float()
        self.reset_buf = torch.from_numpy(np.concatenate([r[3] for r in results])).long()
        time_outs = torch.from_numpy(np.concatenate([r[4] for r in results]))

        self.extras = {"time_outs": time_outs}
        infos = [r[5] for r in results if r[5] is not None]
        if infos:
            ep = {}
            for k in infos[0]:
                total = sum(i[k][0] for i in infos)
                count = sum(i[k][1] for i in infos)
                ep["rew_" + k] = torch.tensor(total / count / self.max_episode_length_s)
            self.extras["episode"] = ep
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
