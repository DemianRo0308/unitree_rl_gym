# G1 walking on CPU MuJoCo: new member project writeup

**Result:** the Unitree G1 (12-DoF legs) learns to walk in simulation from scratch. Training ran on a laptop CPU (Apple M1, 8 GB RAM, no GPU), and the full pipeline took about 1 h 40 min end to end. The final policy:
- tracks forward commands of 0.5 and 0.8 m/s,
- survives random pushes and changes in friction and mass,
- still walks when run in Unitree's own `deploy_mujoco.py` loop.

| | |
|---|---|
| Videos | `results/full_dr_vx0.5.mp4`, `results/full_dr_vx0.8.mp4` (final policy); `results/minimal_vx0.8.mp4` (minimal-reward baseline) |
| Curves | `results/curves.png` (reward and episode length), `results/reward_terms.png` (each reward term) |
| Policy | `policies/g1_walk.pt` (TorchScript, 47 → 12) |

## 1. Why a new environment

The training code in `unitree_rl_gym` (`legged_gym/`) runs on **Isaac Gym**, which needs an NVIDIA GPU. It cannot run on our machines. So this folder re-implements the same G1 task on **MuJoCo (CPU)** and keeps the same trainer, **rsl_rl v1.0.2 PPO**. The rest of the repo is unchanged.

The observation, action and reward definitions are copied from `legged_gym/envs/g1/`. As a result, a policy trained here also runs in `deploy/deploy_mujoco/deploy_mujoco.py` (Section 6).

| File | Role in the pipeline |
|---|---|
| `g1_model.py` | Builds a light training model from `resources/robots/g1_description`. It drops the meshes (80 MB; mesh collision was the slowest part of a step) and keeps the foot contact spheres. It adds capsules on the pelvis, thighs and shins so a fall still lands on the pelvis and the legs can still collide with each other. A step runs about 2.5× faster than with the original model. |
| `g1_env.py` | **Environment.** `G1Batch` steps N robots: PD control, observations, rewards, terminations, resets and domain randomization. `G1VecEnv` spreads the batches over 8 processes and exposes the rsl_rl `VecEnv` interface. |
| `config.py` | All numbers: observation scales, PD gains, commands, reward scales, domain randomization ranges, PPO hyperparameters. |
| `train.py` | **Collect → update loop.** `OnPolicyRunner` from rsl_rl. |
| `play.py` | **Deterministic evaluation.** No noise, fixed command, mean action. Writes an mp4 or opens the viewer, and exports TorchScript. |
| `plot_curves.py`, `run_all.sh` | Plots the curves; reproduces every run in this writeup. |

### How the pipeline runs (one PPO iteration ≈ 2 s)

1. **Rollout (~1.3 s).** 768 robots each take 24 policy steps at 50 Hz, giving 18,432 transitions. At each step the actor samples a ~ N(μ(obs), σ). The joint targets `default + 0.25·a` are tracked by a PD loop for 4 physics steps of 5 ms.
2. **Advantage (rsl_rl).** The critic V(s) estimates the expected discounted return. GAE (γ = 0.99, λ = 0.95) combines the TD errors along each rollout. Episodes cut off by the 20 s time limit are bootstrapped through `time_outs`, so the critic is not told those episodes really ended.
3. **Update (~0.7 s).** Clipped PPO objective (ε = 0.2) plus value loss and entropy bonus. 5 epochs × 4 minibatches, with an adaptive learning rate that targets KL = 0.01.

## 2. Observation and action space

| Index | Actor observation (47) | Scale |
|---|---|---|
| 0–2 | base angular velocity (body frame) | 0.25 |
| 3–5 | projected gravity (body frame) | 1 |
| 6–8 | command (vx, vy, ωz) | 2, 2, 0.25 |
| 9–20 | joint position − default | 1 |
| 21–32 | joint velocity | 0.05 |
| 33–44 | previous action | 1 |
| 45–46 | sin / cos of a 0.8 s gait-phase clock | 1 |

- The **critic** gets the same 47 values (without noise) plus the base linear velocity, 50 values in total. The real robot has no direct linear-velocity sensor, so only the critic, which is used only in training, sees it.
- **Action:** 12 joint-position offsets. Target = default pose + 0.25 · action. PD gains are kp = 100/100/100/150/40/40 and kd = 2/2/2/4/2/2 (hip pitch/roll/yaw, knee, ankle pitch/roll). Torques are clipped to the motor limits.
- **Commands:** vx ∈ [−0.5, 1.0], vy ∈ [−0.3, 0.3], ωz ∈ [−0.5, 0.5]. They are resampled every 10 s, and commands below 0.2 m/s become "stand still".
- **Episode:** ends on roll > 0.8 rad, pitch > 1.0 rad or pelvis below 0.45 m, or times out after 20 s.

## 3. Reward function: start minimal, add terms only for an observed failure

Each term is multiplied by its scale and by dt = 0.02, then summed. Negative totals are clipped to 0 (as in legged_gym).

### Step 1: the minimal reward from the project brief

Velocity tracking `exp(-|v_cmd - v|²/0.25)` (scale 1.0, plus 0.5 for yaw rate), survival +0.15, torque penalty −1e-5·Σ τ².

After 500 iterations (15 min) the robot never falls (episode length 987/1000) and moves forward, but it is **not walking**. Measured at a 0.5 m/s command (`results/minimal_vx0.8.mp4`):

| Gait metric @ 0.5 m/s | minimal | full | full + DR |
|---|---|---|---|
| actual forward speed (cmd 0.5 / 0.8) | 0.32 / 0.53 | 0.50 / 0.80 | 0.68 / 0.93 |
| time with both feet on the ground | **79 %** | 13 % | 4 % |
| stance-foot sliding speed | **0.34 m/s** | 0.08 | 0.09 |
| swing-foot lift | **2.5 cm** | 6.3 cm | 7.2 cm |
| \|hip roll / yaw\| | 0.12 rad | 0.06 | 0.04 |

It moves forward by **shuffling**: both feet stay on the ground and slide, and the hips splay. It also undershoots the command. The minimal reward never asks for steps, so a shuffle is enough for it.

### Step 2: the terms added, each tied to a failure from Step 1

These are the same terms and scales as `legged_gym/envs/g1/g1_config.py`.

| Term | Scale | Failure it targets |
|---|---|---|
| `contact`: each foot's contact state matches the gait clock (stance for the first 55 % of its phase, legs half a period apart) | +0.18 | double support all the time, no alternating steps |
| `feet_swing_height`: (foot z − 0.08)² while in the air | −20 | 2.5 cm foot lift, toe-dragging |
| `contact_no_vel`: foot velocity² while in contact | −0.2 | stance foot slides 0.34 m/s |
| `hip_pos`: hip roll² + yaw² | −1.0 | splayed or twisted hips |
| `base_height`: (z − 0.78)² | −10 | crouching to gain stability |
| `orientation`, `lin_vel_z`, `ang_vel_xy` | −1.0, −2.0, −0.05 | torso pitching and bouncing |
| `action_rate`, `dof_acc`, `dof_vel` | −0.01, −2.5e-7, −1e-3 | jittery, high-frequency actions (bad for real motors) |
| `dof_pos_limits` (beyond 90 % of range) | −5.0 | riding the joint limits |

With these terms the same policy **walks**:
- 13 % double support,
- 4× less foot sliding,
- 6.3 cm foot clearance,
- exact speed tracking (0.503 m/s at a 0.5 command, 0.804 at 0.8).

## 4. Domain randomization (added once walking worked)

The policy was fine-tuned for 500 more iterations from the walking checkpoint. Each robot gets, at each reset:
- ground and foot friction U(0.1, 1.25),
- pelvis mass +U(−1, 3) kg,
- motor strength ×U(0.9, 1.1),
- a random push of up to 1.0 m/s every 5 s.

Robustness test: 192 robots for 15 s at 0.5 m/s, with randomization and pushes on.

| Policy | fell within 15 s |
|---|---|
| full (no DR) | **89.1 %** |
| full + DR | **11.5 %** |

The reward drop at iteration 2000 in `curves.png` is expected: the task got harder. Episode length recovers from near 0 to about 870/1000.

## 5. Training curves

![curves](results/curves.png)

- **full:** reward rises steadily over 2000 iterations. Episode length reaches about 950 by iteration 800. Checkpoints show the order of learning: at iteration 300 the robot stands in place (0.0 m/s at a 0.5 m/s command), and by iteration 1000 it walks (0.40 m/s).
- **minimal:** its rewards are on a different scale, so compare only its episode length. It survives sooner because it never takes the risk of lifting a foot.

`results/reward_terms.png` breaks down the full run term by term:
- the tracking terms rise first,
- then `contact` keeps rising while the smoothness penalties shrink.

That is the shift from staying up to walking with a rhythm.

| Run | Iterations | Env steps | Wall-clock (M1 CPU) |
|---|---|---|---|
| full | 0 → 2000 | 36.9 M | 66 min |
| full + DR | 2000 → 2500 | 9.2 M | 16 min |
| minimal | 0 → 500 | 9.2 M | 15 min |

Throughput is about 9,000 env steps/s: 8 simulation processes, MLP policy 256-128-64.

## 6. Sim-to-sim check with Unitree's deploy script

The training model is simplified: capsule collisions, 5 ms physics step. As a check, `policies/g1_walk.pt` was run in the unmodified `deploy/deploy_mujoco/deploy_mujoco.py` loop (`configs/g1_mujoco_train.yaml`). That loop uses the original mesh-collision model, 2 ms physics and decimation 10.

| Command | Result over 20 s |
|---|---|
| 0.5 m/s | no fall, 0.42 m/s average |
| 0.8 m/s | no fall, 0.58 m/s average |

The policy transfers but runs slower than commanded. The gap comes from the differences in contact model and timestep. Training with the mesh feet, or randomizing the timestep, would be the next step to close it.

## 7. Differences from the Isaac Gym G1 config, and limitations

- **Policy:** MLP instead of LSTM. It trains faster on CPU, and the gait-phase clock already supplies timing.
- **Scale:** 768 robots instead of 4096, and a narrower command range.
- **Pushes:** up to 1.0 m/s instead of 1.5.
- **Termination:** "pelvis below 0.45 m" replaces Isaac's pelvis-contact check.
- **Foot velocity:** taken by finite differences of foot position.
- **Gait:** a fixed 0.8 s clock imposes the rhythm. The gait is regular but somewhat stiff. Lateral and turning commands were trained but evaluated less than forward walking.
- **Results:** come from one training seed, and the gait metrics are from a single evaluation seed.

## Reproduce

```bash
conda activate unitree-g1          # python 3.10, mujoco 3.2.3
pip install torch tensorboard matplotlib "imageio[ffmpeg]" pyyaml \
    "git+https://github.com/leggedrobotics/rsl_rl.git@v1.0.2"

bash mujoco_train/run_all.sh                       # all three runs (~1 h 40 min on M1)
tensorboard --logdir logs/g1_mujoco                # live curves
python mujoco_train/play.py logs/g1_mujoco/<run> --vx 0.5         # mp4 + exported policy
mjpython mujoco_train/play.py logs/g1_mujoco/<run> --viewer       # interactive (macOS)
mjpython deploy/deploy_mujoco/deploy_mujoco.py g1_mujoco_train.yaml   # Unitree's deploy loop
python mujoco_train/plot_curves.py logs/g1_mujoco/*_full logs/g1_mujoco/*_full_dr logs/g1_mujoco/*_minimal \
    --out curves.png --terms_out reward_terms.png
```
