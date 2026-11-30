"""Training config for G1 (12 DoF legs) on MuJoCo, CPU only.

Values mirror legged_gym/envs/g1/g1_config.py wherever possible, so a policy trained
here uses the same 47-dim observation / 12-dim action layout as the Isaac Gym version
and can be run with deploy/deploy_mujoco/deploy_mujoco.py.
Differences from the Isaac Gym config are marked with "CPU:".
"""

JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]

env = dict(
    num_envs=768,              # CPU: 4096 on GPU
    num_workers=8,             # simulation processes
    num_observations=47,
    num_privileged_obs=50,     # critic also sees base linear velocity
    num_actions=12,
    episode_length_s=20.0,
    sim_dt=0.005,
    decimation=4,              # policy runs at 1 / (0.005 * 4) = 50 Hz
    init_height=0.8,
    default_joint_angles=[-0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
                          -0.1, 0.0, 0.0, 0.3, -0.2, 0.0],
    gait_period=0.8,           # s, phase clock fed to the policy
)

control = dict(
    kp=[100, 100, 100, 150, 40, 40] * 2,
    kd=[2, 2, 2, 4, 2, 2] * 2,
    torque_limits=[88, 139, 88, 139, 50, 50] * 2,
    action_scale=0.25,         # target = default + action_scale * action
    clip_actions=100.0,
)

commands = dict(
    resampling_time=10.0,
    # CPU: narrower than the Isaac Gym ranges ([-1, 1] each) to shorten training
    lin_vel_x=[-0.5, 1.0],
    lin_vel_y=[-0.3, 0.3],
    ang_vel_yaw=[-0.5, 0.5],
)

normalization = dict(
    lin_vel=2.0, ang_vel=0.25, dof_pos=1.0, dof_vel=0.05,
    cmd_scale=[2.0, 2.0, 0.25],
    clip_observations=100.0,
)

noise = dict(
    add_noise=True,
    noise_level=1.0,
    ang_vel=0.2, gravity=0.05, dof_pos=0.01, dof_vel=1.5,
)

termination = dict(
    max_roll=0.8,
    max_pitch=1.0,
    min_base_height=0.45,      # CPU: stands in for the "pelvis touches ground" contact check
)

domain_rand = dict(
    enabled=False,             # turned on with --domain_rand once the robot walks
    friction_range=[0.1, 1.25],
    added_mass_range=[-1.0, 3.0],       # kg on the pelvis
    motor_strength_range=[0.9, 1.1],    # torque multiplier
    push_interval_s=5.0,
    max_push_vel_xy=1.0,                # CPU: 1.5 in the Isaac Gym config
)

rewards = dict(
    tracking_sigma=0.25,
    base_height_target=0.78,
    soft_dof_pos_limit=0.9,
    swing_height_target=0.08,
    only_positive_rewards=True,
)

# Reward scales (multiplied by the policy dt inside the env, like legged_gym).
REWARD_SETS = {
    # The starting point the project doc asks for: track the command, stay alive,
    # don't burn torque.
    "minimal": dict(
        tracking_lin_vel=1.0,
        tracking_ang_vel=0.5,
        alive=0.15,
        torques=-1e-5,
    ),
    # Same terms as legged_gym/envs/g1/g1_config.py (incl. the inherited torque penalty).
    "full": dict(
        tracking_lin_vel=1.0,
        tracking_ang_vel=0.5,
        alive=0.15,
        torques=-1e-5,
        lin_vel_z=-2.0,
        ang_vel_xy=-0.05,
        orientation=-1.0,
        base_height=-10.0,
        dof_acc=-2.5e-7,
        dof_vel=-1e-3,
        action_rate=-0.01,
        dof_pos_limits=-5.0,
        hip_pos=-1.0,
        contact_no_vel=-0.2,
        feet_swing_height=-20.0,
        contact=0.18,
    ),
}

# rsl_rl v1.0.2 OnPolicyRunner config
train = dict(
    seed=1,
    runner=dict(
        policy_class_name="ActorCritic",   # CPU: MLP instead of the LSTM used on GPU
        algorithm_class_name="PPO",
        num_steps_per_env=24,
        save_interval=50,
    ),
    algorithm=dict(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
    policy=dict(
        init_noise_std=0.8,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    ),
)
