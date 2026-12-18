"""Multi-attempt episodes (RL²-style), pure torch so it runs without the simulator.

An *attempt* is one env episode in Isaac Lab's sense: it ends on success, slip, break, drop or
time-out, and the env auto-resets arm and ball. An *episode* is up to N attempts at the same ball: it
ends at the first success or after attempt N. Hidden properties are resampled only when an episode
starts, so later attempts face the same ball (a fresh copy after a break).

- `AttemptTracker` lives on the env. The env's reset event calls `on_reset` for the envs whose
  attempt just ended and resamples properties only where it returns True.
- `MultiAttemptVecEnv` wraps the rsl_rl vec env. The learner sees `done` only at episode end, so
  recurrent state and returns carry across attempts. The policy observation gets two extra values:
  the previous attempt's return (scaled; held for the whole attempt, 0 in the first) and a boundary
  flag (1 on the first step of attempts 2..N only).
"""

import torch

OUTCOMES = ("success", "slip", "ball_break", "object_dropping", "time_out")


class AttemptTracker:
  def __init__(self, num_envs: int, attempts_per_episode: int, device: str | torch.device):
    assert attempts_per_episode >= 1
    self.n_max = attempts_per_episode
    self.attempt = torch.zeros(num_envs, dtype=torch.long, device=device)  # index of the current attempt
    self.started = torch.zeros(num_envs, dtype=torch.bool, device=device)  # had its first reset
    # Set by on_reset for the attempts that just ended; cleared by the wrapper before every step.
    self.attempt_ended = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.episode_ended = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.ended_index = torch.zeros(num_envs, dtype=torch.long, device=device)  # index of the attempt that ended

  def on_reset(self, env_ids: torch.Tensor, success: torch.Tensor) -> torch.Tensor:
    """Attempts of env_ids just ended (success: bool per env_id). Returns True where a new episode starts.

    The first reset of an env always starts an episode and is not an attempt end.
    """
    first = ~self.started[env_ids]
    new = first | success | (self.attempt[env_ids] + 1 >= self.n_max)
    ended = ~first
    self.attempt_ended[env_ids] = ended
    self.episode_ended[env_ids] = ended & new
    self.ended_index[env_ids] = self.attempt[env_ids]
    self.attempt[env_ids] = torch.where(new, 0, self.attempt[env_ids] + 1)
    self.started[env_ids] = True
    return new

  def clear_step_flags(self) -> None:
    self.attempt_ended[:] = False
    self.episode_ended[:] = False


class MultiAttemptVecEnv:
  """rsl_rl vec env (duck-typed) over an Isaac Lab RslRlVecEnvWrapper whose env has `attempts`.

  Logs, in extras["log"], success rate and outcome shares by attempt number over a recent window
  (counts decay by `log_decay` per step).
  """

  def __init__(self, env, reward_scale: float, log_decay: float = 0.99):
    self.env = env
    self.unwrapped = env.unwrapped
    self.tracker: AttemptTracker = self.unwrapped.attempts
    self.num_envs, self.num_actions, self.device = env.num_envs, env.num_actions, env.device
    self.cfg = env.cfg
    self.max_episode_length = env.max_episode_length  # per attempt
    self.reward_scale = reward_scale
    self.log_decay = log_decay
    self.prev_return = torch.zeros(self.num_envs, device=self.device)
    self.flag = torch.zeros(self.num_envs, device=self.device)
    self.acc = torch.zeros(self.num_envs, device=self.device)
    # Outcome terminations this env has (heft-lift has no ball_break), in OUTCOMES order; first wins.
    self.outcomes = [o for o in OUTCOMES if o in self.unwrapped.termination_manager.active_terms]
    assert self.outcomes[0] == "success", self.outcomes
    n = self.tracker.n_max
    self.counts = torch.zeros(n, len(self.outcomes), device=self.device)  # decayed counts [attempt, outcome]

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return self.env.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:
    self.env.episode_length_buf = value

  def _augment(self, obs):
    extra = torch.stack([self.prev_return * self.reward_scale, self.flag], dim=-1)
    obs["policy"] = torch.cat([obs["policy"], extra], dim=-1)
    return obs

  def get_observations(self):
    return self._augment(self.env.get_observations())

  def reset(self):
    out = self.env.reset()
    self.prev_return.zero_(), self.flag.zero_(), self.acc.zero_()
    return out

  def step(self, actions: torch.Tensor):
    self.tracker.clear_step_flags()
    obs, rew, dones, extras = self.env.step(actions)
    t = self.tracker
    att_end, ep_end = t.attempt_ended.clone(), t.episode_ended.clone()
    assert torch.equal(att_end, dones.bool()), "attempt ends must match env dones"
    self.acc += rew
    # outcome of each finished attempt, by attempt index
    tm = self.unwrapped.termination_manager
    outcome = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
    for k in reversed(range(len(self.outcomes))):  # first listed wins
      outcome = torch.where(att_end & tm.get_term(self.outcomes[k]), k, outcome)
    self.counts *= self.log_decay
    idx = att_end & (outcome >= 0)
    self.counts.index_put_((t.ended_index[idx], outcome[idx]), torch.ones(int(idx.sum()), device=self.device),
                           accumulate=True)
    # features for the next observation
    mid = att_end & ~ep_end
    self.prev_return = torch.where(mid, self.acc, torch.where(ep_end, 0.0, self.prev_return))
    self.flag = mid.float()
    self.acc = torch.where(att_end, 0.0, self.acc)
    # learner view
    truncated = extras.get("time_outs", torch.zeros_like(ep_end))
    extras["time_outs"] = ep_end & truncated.bool()
    log = extras.setdefault("log", {})
    totals = self.counts.sum(dim=1).clamp_min(1e-6)
    for i in range(t.n_max):
      log[f"Attempt/success_rate_{i + 1}"] = self.counts[i, 0] / totals[i]  # tensors: no GPU sync per step
      log[f"Attempt/share_{i + 1}"] = totals[i] / totals.sum()
    extras["attempt_end"], extras["attempt_index"], extras["attempt_outcome"] = att_end, t.ended_index.clone(), outcome
    return self._augment(obs), rew, ep_end.to(dones.dtype), extras

  def close(self):
    return self.env.close()
