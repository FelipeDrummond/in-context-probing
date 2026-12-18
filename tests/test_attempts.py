import torch

from icp.attempts import OUTCOMES, AttemptTracker, MultiAttemptVecEnv

N_ENVS, N_ATTEMPTS, SCALE = 64, 4, 0.1


class _Terms:
  def __init__(self, n):
    self.dones = {k: torch.zeros(n, dtype=torch.bool) for k in OUTCOMES}
    self.active_terms = list(OUTCOMES)

  def get_term(self, name):
    return self.dones[name]


class FakeEnv:
  """Vectorised env: each step an attempt ends with prob p_end, outcome drawn uniformly. Resets call the
  tracker as the real reset event does and resample properties only for new episodes."""

  def __init__(self, seed=0, p_end=0.2):
    self.g = torch.Generator().manual_seed(seed)
    self.num_envs, self.num_actions, self.device, self.cfg = N_ENVS, 2, "cpu", None
    self.max_episode_length, self.episode_length_buf = 10, torch.zeros(N_ENVS, dtype=torch.long)
    self.unwrapped = self
    self.attempts = AttemptTracker(N_ENVS, N_ATTEMPTS, "cpu")
    self.termination_manager = _Terms(N_ENVS)
    self.hidden_props = torch.zeros(N_ENVS, 3)
    self.p_end = p_end
    self._reset_ids(torch.arange(N_ENVS))

  def _reset_ids(self, ids):
    new = self.attempts.on_reset(ids, self.termination_manager.get_term("success")[ids])
    ids = ids[new]
    self.hidden_props[ids] = torch.rand(len(ids), 3, generator=self.g)

  def _obs(self):
    return {"policy": torch.zeros(N_ENVS, 3), "privileged": self.hidden_props.clone()}

  def get_observations(self):
    return self._obs()

  def reset(self):
    return self._obs()

  def step(self, actions):
    rew = torch.rand(N_ENVS, generator=self.g)
    end = torch.rand(N_ENVS, generator=self.g) < self.p_end
    kind = torch.randint(len(OUTCOMES), (N_ENVS,), generator=self.g)
    for k, name in enumerate(OUTCOMES):
      self.termination_manager.dones[name] = end & (kind == k)
    if end.any():
      self._reset_ids(end.nonzero()[:, 0])
    return self._obs(), rew, end.long(), {"time_outs": end & (kind == OUTCOMES.index("time_out"))}


def _rollout(steps=400, seed=0):
  env = MultiAttemptVecEnv(FakeEnv(seed), reward_scale=SCALE)
  obs = env.get_observations()
  recs = []
  for _ in range(steps):
    props_before = env.unwrapped.hidden_props.clone()
    prev_obs = obs
    obs, rew, dones, extras = env.step(torch.zeros(N_ENVS, 2))
    recs.append(dict(props_before=props_before, props_after=env.unwrapped.hidden_props.clone(), rew=rew,
                     done=dones.bool(), att_end=extras["attempt_end"], idx=extras["attempt_index"],
                     outcome=extras["attempt_outcome"], time_outs=extras["time_outs"], obs=obs["policy"],
                     prev_obs=prev_obs["policy"]))
  return env, recs


def test_properties_fixed_within_episode_and_resampled_at_episode_end():
  _, recs = _rollout()
  for r in recs:
    same = (r["props_before"] == r["props_after"]).all(dim=-1)
    assert same[~r["done"]].all()  # no learner done -> same ball (also across attempt ends)
    assert (~same[r["done"]]).all()  # episode end -> new ball
  assert any((r["att_end"] & ~r["done"]).any() for r in recs)  # mid-episode attempt ends happened


def test_one_learner_done_per_episode_at_first_success_or_attempt_n():
  _, recs = _rollout()
  success = OUTCOMES.index("success")
  for r in recs:
    assert (r["done"] <= r["att_end"]).all()
    ends_episode = (r["outcome"] == success) | (r["idx"] == N_ATTEMPTS - 1)
    assert torch.equal(r["done"], r["att_end"] & ends_episode)
    assert (r["idx"][r["att_end"]] < N_ATTEMPTS).all()


def test_attempt_index_counts_up_out_of_step():
  _, recs = _rollout()
  expected = torch.zeros(N_ENVS, dtype=torch.long)
  seen_mixed = False
  for r in recs:
    e = r["att_end"]
    assert torch.equal(r["idx"][e], expected[e])
    expected = torch.where(r["done"], 0, torch.where(e, expected + 1, expected))
    seen_mixed |= len(expected.unique()) > 1
  assert seen_mixed  # envs were at different attempt indices at the same time


def test_previous_return_and_boundary_flag():
  _, recs = _rollout()
  acc = torch.zeros(N_ENVS)
  prev = torch.zeros(N_ENVS)
  for r in recs:
    acc += r["rew"]
    mid = r["att_end"] & ~r["done"]
    prev = torch.where(mid, acc, torch.where(r["done"], 0.0, prev))
    acc = torch.where(r["att_end"], 0.0, acc)
    feat_prev, feat_flag = r["obs"][:, -2], r["obs"][:, -1]
    assert torch.allclose(feat_prev, prev * SCALE)
    assert torch.equal(feat_flag, mid.float())  # flag only on the first step of attempts 2..N
    assert r["obs"].shape[-1] == 3 + 2


def test_learner_time_outs_only_at_episode_end():
  _, recs = _rollout()
  t = OUTCOMES.index("time_out")
  for r in recs:
    assert torch.equal(r["time_outs"], r["done"] & (r["outcome"] == t))


def test_single_attempt_tracker_matches_plain_episodes():
  tr = AttemptTracker(4, 1, "cpu")
  assert tr.on_reset(torch.arange(4), torch.zeros(4, dtype=torch.bool)).all()  # first reset
  assert not tr.attempt_ended.any()
  new = tr.on_reset(torch.tensor([1, 2]), torch.tensor([False, True]))
  assert new.all() and tr.episode_ended[[1, 2]].all() and not tr.episode_ended[[0, 3]].any()
