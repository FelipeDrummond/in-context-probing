"""PPO config for ball-lift: Isaac Lab's Franka lift rsl_rl config, with one switch for robust vs oracle.

The two variants differ only in observation groups: the oracle's actor and critic also get the
`privileged` group (true mass, friction, fragile), appended after `policy`.
"""

# Raw actions are clipped before the env. Unclipped, a policy that never found the ball raised its
# noise std to ~2.5 and then its action means diverged (action_rate penalty -1e6, value loss inf).
# 3 still allows +-1.5 rad around the start pose per arm joint (scale 0.5); the grip action clips to 1.
CLIP_ACTIONS = 3.0

VARIANT_OBS_GROUPS: dict[str, dict[str, list[str]]] = {
  "robust": {"policy": ["policy"], "critic": ["policy"]},
  "oracle": {"policy": ["policy", "privileged"], "critic": ["policy", "privileged"]},
}


def runner_cfg(variant: str, seed: int, max_iterations: int, policy: str = "mlp"):
  """rsl_rl OnPolicyRunner config (Isaac Lab configclass). Import inside Isaac Sim only.

  policy "lstm": the same MLP heads behind a 1-layer LSTM (256) for actor and critic, rsl_rl's
  ActorCriticRecurrent. Its hidden state resets only where the learner sees done.
  """
  from isaaclab_rl.rsl_rl import RslRlPpoActorCriticRecurrentCfg
  from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg

  cfg = LiftCubePPORunnerCfg()
  cfg.seed = seed
  cfg.max_iterations = max_iterations
  cfg.experiment_name = "ball_lift"
  cfg.obs_groups = VARIANT_OBS_GROUPS[variant]
  cfg.clip_actions = CLIP_ACTIONS
  if policy == "lstm":
    mlp = cfg.policy
    cfg.policy = RslRlPpoActorCriticRecurrentCfg(
      init_noise_std=mlp.init_noise_std, actor_obs_normalization=mlp.actor_obs_normalization,
      critic_obs_normalization=mlp.critic_obs_normalization, actor_hidden_dims=mlp.actor_hidden_dims,
      critic_hidden_dims=mlp.critic_hidden_dims, activation=mlp.activation,
      rnn_type="lstm", rnn_hidden_dim=256, rnn_num_layers=1,
    )
  else:
    assert policy == "mlp", policy
  return cfg
